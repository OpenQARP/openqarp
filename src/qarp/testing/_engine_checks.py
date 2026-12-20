"""``check_engine``: the §20 engine contract, checked against analytic values.

Failures raise ``AssertionError`` explicitly, never through ``assert``, which
``python -O`` strips.  Algorithm classes are imported inside the checks so
that ``import qarp.testing`` stays cheap.
"""

import functools
import math
from typing import Any, Callable, Mapping, NoReturn

import numpy as np

import qarpx as qx

from .._types import Consumes, Shots
from ..blocks import SimpleBlock
from ..engines import Engine
from ..errors import CapabilityError

_SEED = 12345
# More than any n_shots above _SEED and distinct from it mod 100,003, so no
# per-shot stream or circuit seed is shared with _SEED.
_OTHER_SEED = 2_000_000_011
_THETAS = (0.0, math.pi / 3, math.pi / 2, math.pi)
_THETA = math.pi / 3
_N_SIGMA = 5.0
# The seed checks sample H on this many qubits, the widest circuit the kit builds.
_SEED_WIDTH = 4

# Attributes the base engine and the gradient path write on an engine.
RESERVED_ATTRIBUTES = ("_shift_plans", "_build_generation", "_gradient_rng_state")

_CLAUSES = {
    "structure": "a subclass calls Engine.__init__ first, declares capabilities from "
    "the registries and defines no reserved attribute",
    "shapes": "run() returns one result per primitive, batch_run returns "
    "results[set][prim] at the resolved shots, and a sampled result honours the "
    "result contract",
    "rejections": "an engine handles only the Consumes members and gradient methods it "
    "declares, and one that cannot provide exact amplitudes reports "
    "provides_amplitudes = False",
    "capabilities": "supports_initial_state seeds the register, supports_cbit_readout "
    "records the end-of-shot classical register, and a host statevector simulator takes "
    "the uncompiled stream and returns LSB amplitudes in logical order",
    "seeds": "circuit k of a call is seeded with _circuit_seed(ordinal + k), and every "
    "evaluation draws its own seeds",
    "reuse": "build(rebuild=False) under an unchanged _compile_stamp() keeps the compiled records",
    "values": "results are in LSB order and prim.sub_blocks order, with params bound",
}


def _failure(group: str, check: str, detail: str) -> AssertionError:
    return AssertionError(
        f"check_engine [{group}: {check}] {detail}  (conventions §20: {_CLAUSES[group]})"
    )


def _fail(group: str, check: str, detail: str) -> NoReturn:
    raise _failure(group, check, detail)


def _expect(ok: bool, group: str, check: str, detail: str) -> None:
    if not ok:
        _fail(group, check, detail)


def _expect_capability_error(
    run: Callable[[], object], group: str, check: str, names: str = ""
) -> None:
    try:
        run()
    except CapabilityError as exc:
        _expect(
            names in str(exc), group, check, f"the CapabilityError does not name {names}: {exc}"
        )
        return
    _fail(group, check, "no CapabilityError was raised")


# ── circuits, built per call: a module-level qarpx object outlives the session ──


def _x_on(qubit: int, n: int = 3) -> SimpleBlock:
    b = SimpleBlock(n)
    b.x(qubit)
    return b


def _hadamards(n: int) -> SimpleBlock:
    b = SimpleBlock(n)
    for q in range(n):
        b.h(q)
    return b


def _ry(theta=None) -> SimpleBlock:
    b = SimpleBlock(1)
    b.ry(0, qx.Param.symbol("theta") if theta is None else theta)
    return b


@functools.cache
def _recording_sampler():
    from ..algorithms import Sampler

    class RecordingSampler(Sampler):
        """A ``Sampler`` keeping every raw result the engine hands it."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.raw: list = []

        def run(self, results):
            self.raw.extend(results)
            return super().run(results)

    return RecordingSampler


def _binomial_ok(p_hat: float, p: float, n: int) -> bool:
    """``p_hat`` within five binomial standard deviations of ``p``; exact at 0 and 1."""
    if p in (0.0, 1.0):
        return p_hat == p
    return abs(p_hat - p) <= _N_SIGMA * math.sqrt(p * (1 - p) / n)


def _tvd(a: Mapping, b: Mapping) -> float:
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def _independence_floor(n_shots: int) -> float:
    """Below this, two samples of H on ``_SEED_WIDTH`` qubits share their randomness.

    Two independent n-shot samples of a uniform K-outcome law lie about
    sqrt(K / (π n)) apart in total variation, with standard deviation
    sqrt(0.18 / n); a quarter of the mean is four deviations below it at K = 16.
    """
    return min(0.25, 0.25 * math.sqrt(2**_SEED_WIDTH / (math.pi * n_shots)))


def _mode(dist: Mapping) -> tuple:
    return max(dist, key=dist.__getitem__)


# ── the groups ─────────────────────────────────────────────────────────────


def _check_structure(engine: Engine, seed: int) -> None:
    from ..engines._engine import _checked_n_shots
    from ..engines._gradients import GRADIENT_METHODS

    g = "structure"
    _expect(isinstance(engine, Engine), g, "Engine subclass", f"{type(engine).__name__} is not one")
    _expect(
        getattr(engine, "_seed", None) == seed,
        g,
        "seed kept",
        f"_seed is {getattr(engine, '_seed', None)!r}, not the {seed} passed to make_engine",
    )
    shots: Any = getattr(engine, "_n_shots", None)
    try:
        _checked_n_shots(shots)
    except (TypeError, ValueError) as exc:
        _fail(g, "default shots", f"_n_shots: {exc}")
    _expect(getattr(engine, "_primitives", None) == [], g, "no primitives", "_primitives is not []")
    _expect(
        set(engine.supported_consumes) <= set(Consumes),
        g,
        "supported_consumes",
        f"{engine.supported_consumes!r} is not a set of Consumes members",
    )
    _expect(
        set(engine.gradient_methods) <= set(GRADIENT_METHODS),
        g,
        "gradient_methods",
        f"{sorted(engine.gradient_methods)} is not within {list(GRADIENT_METHODS)}",
    )
    defined = [
        name for name in RESERVED_ATTRIBUTES if hasattr(type(engine), name) or name in vars(engine)
    ]
    _expect(not defined, g, "reserved attributes", f"the engine defines {defined}")


def _check_shapes(make_engine, n_shots: int) -> None:
    from ..algorithms import Sampler

    g = "shapes"
    engine = make_engine(_SEED)
    probe = _recording_sampler()(_ry(), n_shots=n_shots)
    prims = [probe, Sampler(_x_on(0), n_shots=n_shots)]
    engine.build(prims)
    override = n_shots + 1
    sets = [{"theta": 0.3}, {"theta": 0.9}, {"theta": 1.7}]
    rows = engine.batch_run(prims, sets, n_shots=override)
    _expect(
        len(rows) == 3 and all(len(row) == 2 for row in rows),
        g,
        "batch_run",
        f"shape {[len(row) for row in rows]}, not 3 sets of 2 results",
    )
    _expect(len(probe.raw) == 3, g, "batch_run", f"{len(probe.raw)} raw results for 3 sets")
    for r, row in zip(probe.raw, rows, strict=True):
        detail = f"a {type(r).__name__} with n_shots={r.n_shots}, n_qubits={r.n_qubits}"
        _expect(r.n_shots == override, g, "shots override", f"{detail}; batch_run asked {override}")
        _expect(sum(r.counts.values()) == r.n_shots, g, "result counts", detail)
        # A routed engine may sample a wider register; the block's qubit is bit 0.
        _expect(r.n_qubits >= 1 and not getattr(r, "is_exact", False), g, "result width", detail)
        p1 = sum(c for k, c in r.counts.items() if k & 1) / r.n_shots
        _expect(
            abs(p1 - row[0].get((1,), 0.0)) <= 1e-12, g, "result marginal", f"{detail}, P(1)={p1}"
        )
        _expect(all(len(h) == 0 for h in r.cbit_history), g, "cbit_history", f"{detail}, no cbits")
    results = engine.run({"theta": 0.3})
    _expect(len(results) == 2, g, "run()", f"{len(results)} results for 2 primitives")


def _check_rejections(make_engine, n_shots: int, noiseless: bool, skipped: list) -> None:
    from ..algorithms import PauliAveraging, PauliShadow, Sampler, StateVector
    from ..engines._gradients import GRADIENT_METHODS
    from ..operators import QubitOperator

    g = "rejections"
    engine = make_engine(_SEED)
    _expect(
        noiseless or not engine.provides_amplitudes,
        g,
        "noisy engine",
        "checked with noiseless=False, but provides_amplitudes is True",
    )
    if not engine.provides_amplitudes:
        skipped.append(f"{g}: undeclared AMPLITUDES")
        _expect_capability_error(
            lambda: engine.build([Sampler(_x_on(0), n_shots=Shots.EXACT)]), g, "n_shots=EXACT"
        )
        shadow = PauliShadow(QubitOperator("Z0"), _hadamards(1), n_settings=20, seed=0)
        _expect_capability_error(lambda: engine.build([shadow]), g, "requires_noiseless")
    else:
        skipped.append(f"{g}: n_shots=EXACT and requires_noiseless")
        if Consumes.AMPLITUDES in engine.supported_consumes:
            skipped.append(f"{g}: undeclared AMPLITUDES")
        else:
            sv = StateVector(bra=SimpleBlock(1), ket=_ry(_THETA))
            _expect_capability_error(
                lambda: engine.build([sv]), g, "undeclared AMPLITUDES", "supported_consumes"
            )
    undeclared = [
        m for m in GRADIENT_METHODS if m != "default" and m not in engine.gradient_methods
    ]
    if not undeclared:
        skipped.append(f"{g}: undeclared gradient method")
        return
    pa = PauliAveraging(operator=QubitOperator("Z0"), ket=_ry(), n_shots=n_shots)
    engine.build([pa])
    _expect_capability_error(
        lambda: engine.run_gradient({"theta": _THETA}, method=undeclared[0]),
        g,
        f"undeclared gradient method {undeclared[0]!r}",
    )


def _check_capabilities(make_engine, n_shots: int, noiseless: bool, skipped: list) -> None:
    from ..algorithms import Sampler

    g = "capabilities"
    engine = make_engine(_SEED)
    # A routing engine may reject initial_state on a routed circuit (§20).
    if engine.supports_initial_state and not engine._routed():
        seeded = Sampler(SimpleBlock(1), n_shots=n_shots, initial_state=np.array([0, 1.0 + 0j]))
        engine.build([seeded])
        (dist,) = engine.run()
        ok = dist.get((1,), 0.0) == 1.0 if noiseless else _mode(dist) == (1,)
        _expect(ok, g, "initial_state", f"seeding |1⟩ gave {dict(dist)}")
    else:
        skipped.append(f"{g}: initial_state")

    if engine.supports_cbit_readout:
        # The qubit ends in |0⟩ and the cbits differ, so neither a final-qubit
        # readout nor a reversed register gives (0, 1).
        block = SimpleBlock(1)
        block.x(0)
        block.measure(0, 1)
        block.reset(0)
        block.measure(0, 0)
        sampler = Sampler(block, n_shots=n_shots, measured_cbits=[0, 1])
        engine.build([sampler])
        # run() and a sweep reach the results through different hooks.
        for call, read in (
            ("run", lambda: engine.run()[0]),
            ("batch_run", lambda: engine.batch_run([sampler], [{}])[0][0]),
        ):
            try:
                dist = read()
            except ValueError as exc:
                _fail(
                    g,
                    "cbit readout",
                    f"{call}: {exc}; return results with n_cbits and cbit_history",
                )
            ok = dist.get((0, 1), 0.0) == 1.0 if noiseless else _mode(dist) == (0, 1)
            _expect(
                ok,
                g,
                "cbit readout",
                f"{call}: |1⟩ in cbit 1 and |0⟩ in cbit 0 read {dict(dist)}",
            )
    else:
        skipped.append(f"{g}: cbit readout")

    if not engine.provides_amplitudes:
        skipped.append(f"{g}: host statevector")
        return
    engine._pre_run()
    sim = engine._host_statevector_simulator(2)
    if sim is None:
        skipped.append(f"{g}: host statevector")
        return
    x0 = [qx.Command(qx.GateType.X, 0)]
    sv = np.asarray(sim.statevector(x0, 2))
    _expect(abs(abs(sv[1]) - 1) <= 1e-12, g, "host statevector", f"X on qubit 0 gave {sv}")
    if engine.supports_initial_state:
        psi = np.array([0, 0, 1.0, 0], dtype=np.complex128)
        sv = np.asarray(sim.statevector(x0, 2, initial_state=psi))
        _expect(
            abs(abs(sv[3]) - 1) <= 1e-12,
            g,
            "host statevector initial_state",
            f"X on qubit 0 of |10⟩ gave {sv}",
        )


def _check_seeds(make_engine, n_shots: int) -> None:
    from ..algorithms import Sampler

    g = "seeds"

    def sample(seed: int, copies: int = 1) -> list:
        engine = make_engine(seed)
        engine.build([Sampler(_hadamards(_SEED_WIDTH), n_shots=n_shots) for _ in range(copies)])
        return engine.run()

    def sweep(seed: int, n_sets: int) -> list:
        engine = make_engine(seed)
        prim = Sampler(_hadamards(_SEED_WIDTH), n_shots=n_shots)
        engine.build([prim])
        return engine.batch_run([prim], [{} for _ in range(n_sets)])

    floor = _independence_floor(n_shots)
    base = sample(_SEED)
    _expect(base == sample(_SEED), g, "equal seeds, run()", "the counts differ")
    _expect(sweep(_SEED, 3) == sweep(_SEED, 3), g, "equal seeds, batch_run", "the counts differ")
    tvd = _tvd(base[0], sample(_OTHER_SEED)[0])
    _expect(
        tvd > floor,
        g,
        "different seeds",
        f"seeds {_SEED} and {_OTHER_SEED} give counts {tvd:.4f} apart in total "
        f"variation, below {floor:.4f}",
    )
    twins = sample(_SEED, copies=2)
    tvd = _tvd(twins[0], twins[1])
    _expect(
        tvd > floor,
        g,
        "per-circuit seeds",
        f"two identical Samplers of one call drew counts {tvd:.4f} apart in total "
        f"variation, below {floor:.4f}",
    )
    first, second = (row[0] for row in sweep(_SEED, 2))
    _expect(first != second, g, "per-set seeds", "two identical batch_run sets drew equal counts")


def _check_reuse(make_engine, n_shots: int) -> None:
    from ..algorithms import Sampler

    engine = make_engine(_SEED)
    prim = Sampler(_hadamards(2), n_shots=n_shots)
    engine.build([prim])
    before = list(prim.compiled)
    engine.build([prim], rebuild=False)
    _expect(
        len(before) == len(prim.compiled)
        and all(a is b for a, b in zip(before, prim.compiled, strict=False)),
        "reuse",
        "build(rebuild=False)",
        "an unchanged engine compiled the primitive again",
    )


def _check_values(make_engine, n_shots: int, noiseless: bool, skipped: list) -> None:
    from ..algorithms import PauliAveraging, Sampler, StateVector
    from ..operators import QubitOperator

    g = "values"
    engine = make_engine(_SEED)
    engine.build([Sampler(_x_on(0), n_shots=n_shots), Sampler(_x_on(1), n_shots=n_shots)])
    x0, x1 = engine.run()
    if noiseless:
        ok = dict(x0) == {(1, 0, 0): 1.0} and dict(x1) == {(0, 1, 0): 1.0}
        got = f"{dict(x0)} and {dict(x1)}"
    else:
        ok = (_mode(x0), _mode(x1)) == ((1, 0, 0), (0, 1, 0))
        got = f"most frequent outcomes {_mode(x0)} and {_mode(x1)}"
    _expect(ok, g, "LSB and result order", f"X on qubit 0, then on qubit 1, of 3 gave {got}")

    # Bound by run(), and odd in θ: a sign error in binding shows.
    theta = _THETA if noiseless else math.pi / 2
    ry = Sampler(_ry(), n_shots=n_shots)
    engine.build([ry, PauliAveraging(operator=QubitOperator("X0"), ket=_ry(), n_shots=n_shots)])
    dist, x = engine.run({"theta": theta})
    if not noiseless:
        _expect(x > 0, g, "run(params)", f"⟨X⟩ on Ry(π/2)|0⟩ is {x:.4f}, not positive")
        skipped.append(f"{g}: analytic values")
        return
    p1 = dist.get((1,), 0.0)
    _expect(
        _binomial_ok(p1, math.sin(theta / 2) ** 2, n_shots),
        g,
        "run(params)",
        f"P(1) of Ry(π/3)|0⟩ = {p1}, not sin²(π/6) = 0.25",
    )
    sigma = math.cos(theta) / math.sqrt(n_shots)
    _expect(
        abs(x - math.sin(theta)) <= _N_SIGMA * sigma,
        g,
        "run(params)",
        f"⟨X⟩ on Ry(π/3)|0⟩ = {x:.4f}, not sin(π/3) = {math.sin(theta):.4f}",
    )

    pa = PauliAveraging(
        operator=QubitOperator("Z0") + 2 * QubitOperator("X0"), ket=_ry(_THETA), n_shots=n_shots
    )
    engine.build([Sampler(_hadamards(1), n_shots=n_shots), pa])
    h, zx = engine.run()
    _expect(_binomial_ok(h.get((1,), 0.0), 0.5, n_shots), g, "H", f"P(1) = {h.get((1,), 0.0)}")
    z, xv = math.cos(_THETA), math.sin(_THETA)
    sigma = math.sqrt((1 - z**2) + 4 * (1 - xv**2)) / math.sqrt(n_shots)
    _expect(
        abs(zx - (z + 2 * xv)) <= _N_SIGMA * sigma,
        g,
        "PauliAveraging Z + 2X",
        f"{zx:.4f}, not cos θ + 2 sin θ = {z + 2 * xv:.4f} at θ = π/3",
    )

    engine.build([ry])
    rows = engine.batch_run([ry], [{"theta": t} for t in _THETAS])
    for t, (dist,) in zip(_THETAS, rows, strict=True):
        p1 = dist.get((1,), 0.0)
        _expect(
            _binomial_ok(p1, math.sin(t / 2) ** 2, n_shots),
            g,
            "Ry sweep",
            f"P(1) = {p1} at θ = {t:.4f}, not sin²(θ/2) = {math.sin(t / 2) ** 2:.4f}",
        )

    if engine.provides_amplitudes:
        engine.build([Sampler(_x_on(0), n_shots=Shots.EXACT)])
        try:
            (dist,) = engine.run()
        except Exception as exc:
            raise _failure(
                g,
                "n_shots=EXACT",
                f"{type(exc).__name__}: {exc}; an engine with provides_amplitudes True "
                "serves n_shots=EXACT, else it sets provides_amplitudes False",
            ) from exc
        _expect(dict(dist) == {(1, 0, 0): 1.0}, g, "n_shots=EXACT", f"gave {dict(dist)}")
    else:
        skipped.append(f"{g}: n_shots=EXACT")

    if Consumes.AMPLITUDES in engine.supported_consumes:
        engine.build([StateVector(bra=SimpleBlock(1), ket=_ry(_THETA))])
        (overlap,) = engine.run()
        _expect(
            abs(overlap - math.cos(_THETA / 2)) <= 1e-12,
            g,
            "StateVector overlap",
            f"⟨0|Ry(π/3)|0⟩ = {overlap}, not cos(π/6)",
        )
    else:
        skipped.append(f"{g}: StateVector overlap")

    if "parameter-shift" in engine.gradient_methods:
        grad_prim = PauliAveraging(operator=QubitOperator("Z0"), ket=_ry(), n_shots=n_shots)
        engine.build([grad_prim])
        (grad,) = engine.run_gradient({"theta": _THETA}, method="parameter-shift")
        f_plus, f_minus = math.cos(_THETA + math.pi / 2), math.cos(_THETA - math.pi / 2)
        sigma = math.sqrt((1 - f_plus**2) + (1 - f_minus**2)) / (2 * math.sqrt(n_shots))
        _expect(
            abs(grad[0] + math.sin(_THETA)) <= _N_SIGMA * sigma,
            g,
            "parameter shift",
            f"d⟨Z⟩/dθ = {grad[0]:.4f}, not -sin θ = {-math.sin(_THETA):.4f} at θ = π/3",
        )
    else:
        skipped.append(f"{g}: parameter shift")


def check_engine(
    make_engine: Callable[[int], Engine],
    *,
    noiseless: bool = True,
    n_shots: int = 4000,
) -> tuple[str, ...]:
    """Check an engine against the extension contract (conventions §20).

    ``make_engine(seed)`` returns a fresh engine; one with a device needs at
    least 4 qubits.  The groups run in order: structure, shapes, rejections,
    capabilities, seeds, reuse and values.  With ``noiseless`` True, values
    are compared with analytic values at a fixed seed.  With it False, the
    engine must report ``provides_amplitudes`` False, and values are checked
    by their most frequent outcome and their sign.  An exception other than
    the expected ``CapabilityError`` fails the group it escapes from.

    The per-set seed check requires only that two identical ``batch_run``
    sets draw different counts: ``QarpEngine.batch_run`` steps each circuit's
    seed by one per set, which on a trajectory path shifts its per-shot
    streams by one shot (``docs/contributions/to_do.md``).  An engine's
    resource modeler is checked separately, with ``check_resource_modeler``.

    Returns:
        The checks this engine gave nothing to try, as ``"group: check"``,
        for example ``"rejections: undeclared AMPLITUDES"`` on an engine
        that declares it.

    Raises:
        AssertionError: naming the failed check and the §20 clause.
    """
    skipped: list[str] = []
    groups: list[tuple[str, Callable[[], None]]] = [
        ("structure", lambda: _check_structure(make_engine(_SEED), _SEED)),
        ("shapes", lambda: _check_shapes(make_engine, n_shots)),
        ("rejections", lambda: _check_rejections(make_engine, n_shots, noiseless, skipped)),
        ("capabilities", lambda: _check_capabilities(make_engine, n_shots, noiseless, skipped)),
        ("seeds", lambda: _check_seeds(make_engine, n_shots)),
        ("reuse", lambda: _check_reuse(make_engine, n_shots)),
        ("values", lambda: _check_values(make_engine, n_shots, noiseless, skipped)),
    ]
    for group, run in groups:
        try:
            run()
        except AssertionError:
            raise
        except Exception as exc:
            raise _failure(group, "unexpected error", f"{type(exc).__name__}: {exc}") from exc
    return tuple(skipped)
