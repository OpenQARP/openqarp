"""The engine extension contract (conventions §20) from the outside.

``MinimalEngine`` (``tests/minimal_engine.py``) is built from public names
and the §20 hooks only.  Oracles: analytic values (through ``check_engine``,
whose own failures are pinned in ``tests/test_testing``), the H₂ FCI energy
from ``scipy.sparse.linalg.eigsh``, and the §20 hook table itself.
"""

import dataclasses
import inspect

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

import qarpx as qx
from qarp import EXACT, Shots
from qarp.algorithms import VQE, PauliAveraging, Sampler
from qarp.blocks import SimpleBlock
from qarp.engines import CompiledCircuit, Engine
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
