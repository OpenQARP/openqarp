"""``gradient_options`` on the variational algorithms: forwarded as
``run_gradient(options=...)``, checked by the gradient method, and effective on
a sampling engine, where the finite-difference step decides convergence."""

import math
from typing import Any

import numpy as np
import pytest
from sympy import Symbol

from qarp.algorithms import (
    PCE,
    QAOA,
    SSVQE,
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

ALGORITHMS = ["VQE", "QAOA", "SSVQE", "VQD", "AdaptVQE", "AdaptVQD", "PCE", "cPCE"]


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


def _spy(engine) -> list:
    """Record every ``run_gradient`` call on ``engine`` and call through."""
    calls: list = []
    real = engine.run_gradient

    def spy(params, method="default", options=None):
        calls.append((method, options))
        return real(params, method=method, options=options)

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


# ── Effect on a sampling engine ─────────────────────────────────────────────

# Ry(θ)|0⟩ under Z0: E(θ) = cos θ, minimum −1 at θ = π.  SGD at lr = 0.5 from
# θ = 2.0, 20000 shots per term.  A seeded engine redraws the same noise at the
# same θ, so an exactly zero estimate stops SGD for good.  At fd_eps = 0.05 the
# stencil counts differ by about ε·sqrt(2N) ≈ 10 standard deviations while
# |θ − π| ≳ ε, so a stop can only come within ~ε of π, where E + 1 ≤ 1e-3.
SHOTS = 20_000


def _ry_vqe(operator, engine, gradient, options, theta0, maxiter):
    vqe = VQE(
        operator,
        _ry(1),
        initial_parameters=[theta0],
        gradient=gradient,
        optimizer=SGDOptimizer({"lr": 0.5, "maxiter": maxiter}),
        primitive=PauliAveraging(n_shots=SHOTS),
        engine=engine,
        save_energy_history=True,
        gradient_options=options,
    )
    vqe.build()
    return vqe


def test_finite_difference_vqe_reaches_the_ground_energy_of_z0():
    vqe = _ry_vqe(QubitOperator("Z0"), QarpEngine(seed=3), "finite-diff", {"fd_eps": 0.05}, 2.0, 60)
    energy, x = vqe.run()
    assert math.cos(float(np.ravel(x)[0])) + 1 <= 1e-3
    assert abs(energy + 1) <= 1e-2


class _FiniteDiffOnly(MinimalEngine):
    """An engine whose ``"default"`` gradient is finite differences."""

    gradient_methods = frozenset({"finite-diff"})

    def _default_gradient_method(self, prim):
        return "finite-diff"


def test_default_method_takes_the_options_of_the_method_it_resolves_to():
    # Options are checked against the resolved method, not against "default".
    engine = _FiniteDiffOnly(seed=3)
    calls = _spy(engine)
    vqe = _ry_vqe(QubitOperator("Z0"), engine, True, {"fd_eps": 0.05}, 2.0, 60)
    (prim,) = engine._primitives
    assert engine.resolve_gradient_method(prim, "default") == "finite-diff"
    energy, x = vqe.run()
    assert calls and all(call == ("default", {"fd_eps": 0.05}) for call in calls)
    assert math.cos(float(np.ravel(x)[0])) + 1 <= 1e-3
    assert abs(energy + 1) <= 1e-2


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
    # median of 9 seeds needs 5 such runs to pass.
    gaps = [
        _tail_gap(_ry_vqe(operator, QarpEngine(seed=seed), "finite-diff", None, 0.5, 80))
        for seed in range(9)
    ]
    assert float(np.median(gaps)) > 0.15
