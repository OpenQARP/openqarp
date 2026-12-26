"""The engine extension contract (conventions §20) from the outside.

``MinimalEngine`` (``tests/minimal_engine.py``) is built from public names
and the §20 hooks only.  Oracles: analytic values (through ``check_engine``,
whose own failures are pinned in ``tests/test_testing``), the H₂ FCI energy
from ``scipy.sparse.linalg.eigsh``, the central difference of ``cos``, the §20
hook table, and §20's ``qarpx`` list against the committed stub.
"""

import ast
import dataclasses
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

import qarpx as qx
from qarp import EXACT, Shots
from qarp.algorithms import VQE, PauliAveraging, Sampler, StateVector
from qarp.blocks import SimpleBlock
from qarp.engines import CompiledCircuit, Engine, QarpEngine
from qarp.errors import CapabilityError
from qarp.operators import QubitOperator
from qarp.testing import check_engine
from tests.minimal_engine import MinimalEngine

_EMPTY = inspect.Parameter.empty
_KW = inspect.Parameter.KEYWORD_ONLY

# The §20 hook table: name → (parameter, keyword-only, default) after ``self``.
HOOKS = {
    "__init__": [("seed", True, None), ("n_shots", True, 10_000)],
    "_compile_one": [("flat", False, _EMPTY), ("block_n_qubits", False, _EMPTY)],
    "_compile_stamp": [],
    "_dispatch_one": [
        ("prim", False, _EMPTY),
        ("compiled", False, _EMPTY),
        ("ordinal", False, _EMPTY),
        ("params", False, _EMPTY),
    ],
    "_sweep": [
        ("primitives", False, _EMPTY),
        ("compiled_per_prim", False, _EMPTY),
        ("param_sets", False, _EMPTY),
        ("shots_override", False, _EMPTY),
    ],
    "_post_compile_check": [
        ("prim", False, _EMPTY),
        ("compiled", False, _EMPTY),
        ("layout", False, _EMPTY),
    ],
    "_pre_run": [],
    "_pre_dispatch_check": [("prim", False, _EMPTY)],
    "_routed": [],
    "_default_gradient_method": [("prim", False, _EMPTY)],
    "_host_statevector_simulator": [("n_qubits", False, _EMPTY)],
    "resource_modeler": [],
    "_circuit_seed": [("ordinal", False, _EMPTY)],
    "_resolve_shots": [("prim", False, _EMPTY), ("override", False, None)],
    "_reject_true_mcm": [
        ("commands", False, _EMPTY),
        ("primitive_name", True, _EMPTY),
        ("reason", True, _EMPTY),
    ],
}
COMPILED_CIRCUIT_FIELDS = [
    "commands",
    "n_qubits",
    "stamp",
    "layout",
    "program",
    "parametric",
    "bound",
    "mid_circuit",
]


# ── hook table ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(HOOKS))
def test_hook_signature_is_pinned(name):
    params = list(inspect.signature(getattr(Engine, name)).parameters.values())[1:]
    got = [(p.name, p.kind is _KW, p.default) for p in params]
    assert got == HOOKS[name], f"Engine.{name} changed: a §20 extension-contract change"


def test_capability_defaults_are_pinned():
    from qarp import Consumes

    assert Engine.supported_consumes == frozenset({Consumes.COUNTS})
    assert Engine.supports_initial_state is False
    assert Engine.supports_cbit_readout is False
    assert Engine.gradient_methods == frozenset()
    assert isinstance(inspect.getattr_static(Engine, "provides_amplitudes"), property)
    assert [f.name for f in dataclasses.fields(CompiledCircuit)] == COMPILED_CIRCUIT_FIELDS


# ── §20's qarpx surface ────────────────────────────────────────────────────

STUB = Path(__file__).resolve().parents[2] / "src" / "qarpx" / "python" / "qarpx.pyi"
# Every name §20 lists from ``qarpx``, with the members it names; a constructor
# is ``__init__``, "+" and "len" are ``__add__`` and ``__len__``.  §20 names no
# individual gate set.
ROUTING_FIELDS = ("commands", "initial_logical_to_physical", "final_logical_to_physical")
QARPX_SURFACE = {
    "Command": (
        "__init__",
        "gate",
        "qubits",
        "cbits",
        "params",
        "condition_bits",
        "is_parametric",
        "remap_qubits",
    ),
    "GateType": (),
    "substitute_all": (),
    "GateSet": (),
    "reindex_sampling_result": (),
    "SamplingResult": ("__init__",),
    "Param": ("value", "is_symbolic", "is_concrete"),
    "QarpSimulator": ("__init__", "run", "batch_run", "statevector"),
    "NoiseModel": ("enabled",),
    "Transpiler": ("__init__", "transpile", "transpile_and_optimize"),
    "route": (),
    "RoutingOptions": ("__init__", "arch", "directedness", "initial_mapping"),
    "RoutingResult": ROUTING_FIELDS,
    "compile_for_device": (),
    "CompiledCircuit": ROUTING_FIELDS,
    "Architecture": ("__init__", "n_qubits", "edges"),
    "PauliChannelTable": ("__init__", "two_qubit", "__add__", "__len__"),
    "Device": (
        "__init__",
        "n_qubits",
        "architecture",
        "noise_model",
        "gate_set",
        "directedness",
        "check_fits",
    ),
}


def _stub_members() -> dict[str, set[str]]:
    """Top-level stub names, each with the names defined in its class body."""
    members: dict[str, set[str]] = {}
    for node in ast.parse(STUB.read_text()).body:
        if isinstance(node, ast.ClassDef):
            body = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    body.add(item.target.id)
            members[node.name] = body
        elif isinstance(node, ast.FunctionDef):
            members[node.name] = set()
    return members


CONVENTIONS = Path(__file__).resolve().parents[2] / "docs" / "contracts" / "qarp_conventions.md"
_TOKEN = re.compile(r"`([^`]+)`|\(|\)|\bconstructors?\b|the same three fields|\s/\s", re.I)
_OPERATORS = {"+": "__add__", "len": "__len__"}


def _section_20_qarpx_list() -> dict[str, set[str]]:
    """§20's "from `qarpx`:" bullet as name → members.  A parenthesised list or
    "constructor" names members of the last name, `` / `` continues ``X.member``,
    and "the same three fields" copies the last name that has members."""
    text = CONVENTIONS.read_text()
    start = text.index("- from `qarpx`:")
    bullet = " ".join(text[start : text.index("\n- **", start)].split())
    bullet = re.sub(r"not `qarp\.[^`]+`", "", bullet[len("- from `qarpx`:") :])
    # Any other negation would be read as a promise.
    assert not re.search(r"\b(not|but|except|without)\b", bullet, re.I), bullet
    surface: dict[str, set[str]] = {}
    order: list[str] = []
    depth, owner, slash = 0, "", False
    for match in _TOKEN.finditer(bullet):
        token, word = match.group(1), match.group(0)
        if word == "(":
            depth += 1
        elif word == ")":
            depth -= 1
        elif word.strip() == "/":
            slash = True
            continue
        elif word.lower().startswith("constructor"):
            surface[owner].add("__init__")
        elif word.lower() == "the same three fields":
            surface[owner] |= surface[next(n for n in reversed(order[:-1]) if surface[n])]
        elif depth > 0:
            surface[owner].add(_OPERATORS.get(token, token))
        elif slash:
            surface[owner].add(token)
        else:
            name, _, member = token.removeprefix("qx.").removesuffix("()").partition(".")
            if name not in surface:
                surface[name] = set()
                order.append(name)
            owner = name
            if member:
                surface[name].add(member)
        slash = False
    assert depth == 0, "unbalanced parentheses in §20's qarpx bullet"
    return surface


def test_the_surface_table_is_section_20s_list():
    assert _section_20_qarpx_list() == {k: set(v) for k, v in QARPX_SURFACE.items()}


@pytest.mark.parametrize("name", sorted(QARPX_SURFACE))
def test_qarpx_surface_names_exist_in_the_stub_and_the_module(name):
    stub = _stub_members()
    assert name in stub, f"qx.{name} is in §20's list but not in the stub"
    missing = [m for m in QARPX_SURFACE[name] if m not in stub[name]]
    assert not missing, f"qx.{name} lacks {missing} in the stub"
    live = getattr(qx, name)
    assert [m for m in QARPX_SURFACE[name] if not _defines(live, m)] == []


def _defines(cls, member: str) -> bool:
    found = vars(cls).get(member)
    # nanobind gives every class an ``__init__`` slot wrapper, constructor or not.
    return found is not None and not (
        member == "__init__" and type(found).__name__ == "wrapper_descriptor"
    )


# ── the "default" gradient hook ────────────────────────────────────────────

_THETA, _FD_EPS = 0.7, 0.1


def _cos_theta(n_shots=EXACT) -> PauliAveraging:
    """⟨Z⟩ = cos θ on Ry(θ)|0⟩."""
    ket = SimpleBlock(1)
    ket.ry(0, qx.Param.symbol("theta"))
    return PauliAveraging(operator=QubitOperator("Z0"), ket=ket, n_shots=n_shots)


class _FiniteDiffEngine(MinimalEngine):
    """An engine that declares only finite differences and makes them its default."""

    gradient_methods = frozenset({"finite-diff"})

    def _default_gradient_method(self, prim):
        return "finite-diff"


class _UndeclaredDefaultEngine(_FiniteDiffEngine):
    def _default_gradient_method(self, prim):
        return "parameter-shift"


def test_default_resolves_through_the_hook():
    engine, prim = _FiniteDiffEngine(), _cos_theta()
    engine.build([prim])
    assert engine.resolve_gradient_method(prim, "default") == "finite-diff"
    (grad,) = engine.run_gradient({"theta": _THETA}, method="default")
    # Truncation ε²·|f‴|/6 at the default step ε = 1e-5, plus rounding ~1e-15/ε.
    eps = 1e-5
    bound = eps**2 * abs(math.sin(_THETA)) / 6 + 1e-15 / eps
    assert abs(grad[0] + math.sin(_THETA)) <= bound


def test_default_takes_the_options_of_the_method_it_resolves_to():
    engine = _FiniteDiffEngine()
    engine.build([_cos_theta()])
    (grad,) = engine.run_gradient({"theta": _THETA}, method="default", options={"fd_eps": _FD_EPS})
    # The exact central difference of cos at the given step, not at the default.
    central = -math.sin(_THETA) * math.sin(_FD_EPS) / _FD_EPS
    assert grad[0] == pytest.approx(central, abs=1e-12)


def test_default_needs_the_hook_on_a_finite_difference_engine():
    class _NoHook(MinimalEngine):
        gradient_methods = frozenset({"finite-diff"})

    engine = _NoHook()
    engine.build([_cos_theta()])
    with pytest.raises(CapabilityError, match="'parameter-shift'"):
        engine.run_gradient({"theta": _THETA}, method="default")


def test_a_hook_returning_an_undeclared_method_is_refused():
    engine = _UndeclaredDefaultEngine()
    engine.build([_cos_theta()])
    with pytest.raises(CapabilityError, match="no 'parameter-shift' gradient"):
        engine.run_gradient({"theta": _THETA}, method="default")


@pytest.mark.parametrize("returned", ["default", "no-such-method", "hadamard"])
def test_a_hook_returning_no_concrete_method_is_refused(returned):
    class _Bad(_FiniteDiffEngine):
        def _default_gradient_method(self, prim):
            return returned

    engine = _Bad()
    engine.build([_cos_theta()])
    with pytest.raises(
        CapabilityError, match=f"_Bad._default_gradient_method returned '{returned}'"
    ):
        engine.run_gradient({"theta": _THETA}, method="default")


def _sin_theta() -> PauliAveraging:
    """⟨X⟩ = sin θ on Ry(θ)|0⟩."""
    ket = SimpleBlock(1)
    ket.ry(0, qx.Param.symbol("theta"))
    return PauliAveraging(operator=QubitOperator("X0"), ket=ket, n_shots=EXACT)


class _PerPrimitiveEngine(MinimalEngine):
    """``"default"`` is the method paired with each primitive in ``methods``."""

    gradient_methods = frozenset({"finite-diff", "spsa", "parameter-shift"})

    def __init__(self, methods, **kwargs):
        super().__init__(**kwargs)
        self.methods = methods

    def _default_gradient_method(self, prim):
        return next(method for p, method in self.methods if p is prim)


_SPSA_C0 = 0.2


def _central(step: float) -> float:
    """The exact central difference of cos θ at ``step``."""
    return -math.sin(_THETA) * math.sin(step) / step


def test_a_hook_may_pick_a_method_per_primitive():
    fd, spsa, shift = _cos_theta(), _cos_theta(), _sin_theta()
    engine = _PerPrimitiveEngine([(fd, "finite-diff"), (spsa, "spsa"), (shift, "parameter-shift")])
    engine.build([fd, spsa, shift])
    options = {"fd_eps": _FD_EPS, "spsa_c0": _SPSA_C0}
    grads = engine.run_gradient({"theta": _THETA}, method="default", options=options)
    # One-parameter SPSA is the central difference at spsa_c0 whatever the
    # direction drawn; parameter shift is exact.  Each group must get its own
    # step: a default or swapped step misses by ~1e-3.
    want = [_central(_FD_EPS), _central(_SPSA_C0), math.cos(_THETA)]
    assert [g[0] for g in grads] == pytest.approx(want, abs=1e-12)


def test_qarp_engine_default_is_unchanged():
    engine = QarpEngine()
    ket = SimpleBlock(1)
    ket.ry(0, qx.Param.symbol("theta"))
    exact = StateVector(ket=ket, operator=QubitOperator("Z0"))
    sampled = _cos_theta(n_shots=1000)
    engine.build([exact, sampled])
    assert engine.resolve_gradient_method(exact, "default") == "adjoint"
    assert engine.resolve_gradient_method(sampled, "default") == "parameter-shift"


# ── Engine.__init__ ────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_shots_are_a_value_error(bad):
    with pytest.raises(ValueError, match="positive integer"):
        MinimalEngine(n_shots=bad)


@pytest.mark.parametrize("bad", [1.5, True, "100"])
def test_non_integer_shots_are_a_type_error(bad):
    with pytest.raises(TypeError, match="positive integer"):
        MinimalEngine(n_shots=bad)


def test_numpy_integer_and_exact_shots_are_accepted():
    assert MinimalEngine(n_shots=np.int64(100))._n_shots == 100
    assert MinimalEngine(n_shots=EXACT)._n_shots is Shots.EXACT


# ── a third-party engine end to end ────────────────────────────────────────


def test_minimal_engine_passes_the_conformance_kit():
    """Sampler (LSB, H), PauliAveraging Z + 2X, a batch_run Ry sweep, the
    EXACT readout and parameter-shift run_gradient, against analytic values."""
    skipped = check_engine(MinimalEngine)
    assert "rejections: undeclared AMPLITUDES" not in skipped  # COUNTS only: checked


def test_minimal_engine_sampler_reads_lsb():
    b = SimpleBlock(2)
    b.x(1)
    engine = MinimalEngine(seed=1)
    engine.build([Sampler(b, n_shots=50)])
    assert dict(engine.run()[0]) == {(0, 1): 1.0}


def test_minimal_engine_vqe_reaches_h2_fci(h2_ev):
    wfn, qop = h2_ev
    fci = eigsh(qop.sparse_matrix(4), k=1, which="SA")[0][0]
    vqe = VQE(
        operator=qop,
        ket=wfn,
        primitive=PauliAveraging(n_shots=EXACT),
        engine=MinimalEngine(),
        initial_parameters=np.zeros(len(wfn.build().symbols)),
        gradient=True,
    )
    vqe.build()
    energy, _ = vqe.run()
    assert energy == pytest.approx(fci, abs=1e-6)


# ── a constructible SamplingResult ────────────────────────────────────────


def test_sampling_result_fields_read_back():
    sr = qx.SamplingResult({0b01: 3, 0b10: 1}, 4, 2, n_cbits=1, cbit_history=[[1], [0], [1], [1]])
    assert (sr.counts, sr.n_shots, sr.n_qubits, sr.n_cbits) == ({1: 3, 2: 1}, 4, 2, 1)
    assert sr.cbit_history == [[True], [False], [True], [True]]
    assert list(sr.statevector) == []


def test_sampling_result_accepts_numpy_keys_counts_and_bits():
    keys, counts = np.unique(np.array([0, 3, 3, 3]), return_counts=True)
    history = [[np.True_, 0], [np.int64(1), False], [False, 1], [1, np.False_]]
    sr = qx.SamplingResult(
        dict(zip(keys, counts, strict=True)), 4, 2, n_cbits=2, cbit_history=history
    )
    assert sr.counts == {0: 1, 3: 3}
    assert sr.cbit_history == [[True, False], [True, False], [False, True], [True, False]]


def test_sampling_result_drops_zero_counts():
    """A bincount-style merge leaves zero entries; they never reach counts."""
    assert qx.SamplingResult({0: 0, 1: 4}, 4, 1).counts == {1: 4}


@pytest.mark.parametrize(
    "counts, n_shots, n_qubits, kwargs, match",
    [
        ({}, 0, 1, {}, "n_shots must lie"),
        ({0: 1}, 1, 65, {}, "n_qubits must lie"),
        ({0: 1, 1: 1}, 3, 1, {}, "counts sum to 2"),
        ({0: -1, 1: 2}, 1, 1, {}, "negative count"),
        ({0: 2**31}, 1, 1, {}, "count above"),
        ({-1: 1}, 1, 1, {}, "negative key"),
        ({0b100: 1}, 1, 2, {}, "has bits at or above"),
        ({0: 2}, 2, 1, {"n_cbits": 1, "cbit_history": [[1]]}, "1 rows, not n_shots"),
        ({0: 2}, 2, 1, {"n_cbits": 1, "cbit_history": [[1], [0, 1]]}, "row 1 has 2 bits"),
        ({0: 1}, 1, 1, {"n_cbits": 0, "cbit_history": [[1]]}, "empty when n_cbits == 0"),
    ],
    ids=[
        "no-shots",
        "too-wide",
        "sum",
        "negative-count",
        "count-above-int-max",
        "negative-key",
        "key-too-wide",
        "row-count",
        "ragged-row",
        "history-without-cbits",
    ],
)
def test_sampling_result_rejects_invalid_input(counts, n_shots, n_qubits, kwargs, match):
    with pytest.raises(ValueError, match=match):
        qx.SamplingResult(counts, n_shots, n_qubits, **kwargs)


@pytest.mark.parametrize(
    "history",
    [["01"], [b"\x00\x01"], [[2, 0]], [[0.5, 0]], [[None, 0]]],
    ids=["str-row", "bytes-row", "two", "float", "none"],
)
def test_sampling_result_rejects_non_bit_cbit_history(history):
    """A str row would read as [True, True]; only bools and 0/1 integers are bits."""
    with pytest.raises(ValueError, match="cbit_history row 0"):
        qx.SamplingResult({0: 1}, 1, 1, n_cbits=2, cbit_history=history)


class _PairlessItems(dict):
    """A Mapping whose items() yields 3-lists; the constructor must not read it."""

    def items(self):  # type: ignore[override]
        return [[1, 2, 3]]


class _LyingRow(list):
    """A row whose __len__ claims more bits than iteration yields."""

    def __len__(self) -> int:
        return 3


def test_sampling_result_reads_counts_by_key_not_items():
    assert qx.SamplingResult(_PairlessItems({1: 2}), 2, 1).counts == {1: 2}


def test_sampling_result_counts_bits_as_iterated():
    with pytest.raises(ValueError, match="cbit_history row 0 has 1 bits"):
        qx.SamplingResult({0: 1}, 1, 1, n_cbits=3, cbit_history=[_LyingRow([1])])


@pytest.mark.parametrize(
    "counts, n_shots",
    [({0: 1}, True), ({True: 1}, 1), ({1: True}, 1)],
    ids=["n_shots", "key", "count"],
)
def test_sampling_result_rejects_bool_integers(counts, n_shots):
    with pytest.raises(TypeError, match="not bool"):
        qx.SamplingResult(counts, n_shots, 1)


def test_sampling_result_still_accepts_bool_bits():
    assert qx.SamplingResult({0: 1}, 1, 1, n_cbits=1, cbit_history=[[True]]).cbit_history == [
        [True]
    ]


def test_constructed_result_feeds_a_primitive():
    """``Sampler.run`` on a constructed result gives counts / n_shots."""
    b = SimpleBlock(2)
    prim = Sampler(b, n_shots=8)
    prim.build()
    dist = prim.run([qx.SamplingResult({0b01: 6, 0b11: 2}, 8, 2)])
    assert dict(dist) == {(1, 0): 0.75, (1, 1): 0.25}


def test_constructed_result_reindexes_to_logical_order():
    """Logical qubit 0 on physical qubit 1: key 0b01 becomes 0b10."""
    physical = qx.SamplingResult({0b01: 10}, 10, 2)
    logical = qx.reindex_sampling_result(physical, [1, 0])
    assert (logical.counts, logical.n_shots) == ({0b10: 10}, 10)
