"""``qarp.engines.exact_result``: the exact Born distribution of a circuit
with terminal measurements, against a numpy statevector of the unitary prefix.

Each probability below 1e-12 is pruned, so a total falls short of 1 by at most
2**n_qubits * 1e-12; probabilities compare at 1e-10.
"""

import math

import numpy as np
import pytest

import qarp
import qarpx as qx
from qarp.algorithms import Sampler
from qarp.blocks import CompositeBlockBase, ConditionalBlock, SimpleBlock
from qarp.engines import QarpEngine, exact_result
from qarp.errors import CapabilityError

ATOL = 1e-10
G = qx.GateType

# ── numpy oracle (LSB: qubit q is bit q of the index) ───────────────────────

_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_T = np.diag([1, np.exp(0.25j * math.pi)])


def _ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(theta):
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


_ONE_QUBIT = {"h": lambda: _H, "x": lambda: _X, "t": lambda: _T, "ry": _ry, "rz": _rz}


def _apply_1q(psi, u, q, n):
    t = psi.reshape((2,) * n)
    axis = n - 1 - q
    t = np.moveaxis(np.tensordot(u, t, axes=([1], [axis])), 0, axis)
    return t.reshape(-1)


def _apply_cx(psi, c, t, n):
    out = psi.copy()
    idx = np.arange(2**n)
    on = (idx >> c) & 1 == 1
    out[idx[on]] = psi[idx[on] ^ (1 << t)]
    return out


def numpy_state(n, specs, psi0=None):
    """The unitary part of ``specs``; measures and barriers are skipped."""
    psi = np.zeros(2**n, dtype=complex)
    if psi0 is None:
        psi[0] = 1.0
    else:
        psi = np.asarray(psi0, dtype=complex).copy()
    for name, *args in specs:
        if name in ("measure", "mu", "barrier"):
            continue
        if name == "cx":
            psi = _apply_cx(psi, args[0], args[1], n)
        else:
            q, *theta = args
            psi = _apply_1q(psi, _ONE_QUBIT[name](*theta), q, n)
    return psi


def numpy_born(n, specs, psi0=None):
    """``{outcome: probability}`` for outcomes above the prune threshold."""
    probs = np.abs(numpy_state(n, specs, psi0)) ** 2
    return {int(k): float(probs[k]) for k in np.flatnonzero(probs > 1e-12)}


# ── circuits from plain specs, built inside each test ───────────────────────


def build_commands(n, specs):
    """``("measure", q, c)`` is a recorded Measure, ``("mu", q)`` an unrecorded
    one, ``("barrier", q)`` a Barrier; the rest are gates."""
    out = []
    for name, *args in specs:
        if name == "measure":
            block = SimpleBlock(n, name="m")
            block.measure(args[0], args[1])
            block.build()
            out.extend(block.commands())
        elif name == "mu":
            out.append(qx.Command(G.Measure, args[0]))
        elif name == "barrier":
            out.append(qx.Command(G.Barrier, args[0]))
        elif name == "cx":
            out.append(qx.Command(G.CX, args[0], args[1]))
        else:
            gate = {"h": G.H, "x": G.X, "t": G.T, "ry": G.Ry, "rz": G.Rz}[name]
            out.append(qx.Command(gate, *args))
    return out


def as_dict(result):
    assert result.is_exact and result.n_shots == 1
    return dict(zip(result.keys.tolist(), result.probs.tolist(), strict=True))


def assert_same(got, want):
    assert set(got) == set(want), (got, want)
    for key, p in want.items():
        assert abs(got[key] - p) <= ATOL, (key, got[key], p)


class _FakeSimulator:
    """Returns a fixed vector and records what it was asked to simulate."""

    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=complex)
        self.calls = []

    def statevector(self, commands, n_qubits, **kwargs):
        self.calls.append(([c.gate for c in commands], n_qubits, kwargs))
        return self.vector


# The four surviving outcomes have distinct probabilities, so a bit-order
# error shows; qubit 2 ends as NOT qubit 1, so the other four are pruned.
PREFIX = [("ry", 0, 0.7), ("cx", 0, 1), ("ry", 1, 1.9), ("t", 1), ("h", 0), ("rz", 0, 0.4)]
PREFIX += [("x", 2), ("cx", 1, 2), ("ry", 0, 0.3)]


# ── stripping: terminal measures, unrecorded measures, barriers ─────────────


@pytest.mark.parametrize(
    "tail",
    [
        "none",
        "terminal_measures",
        "measures_and_barriers",
        "unrecorded_terminal",
        "measure_then_other_qubit",
    ],
)
def test_matches_numpy_born_distribution(tail):
    n = 3
    specs = list(PREFIX)
    if tail == "terminal_measures":
        specs += [("measure", 0, 0), ("measure", 1, 1), ("measure", 2, 2)]
    elif tail == "measures_and_barriers":
        specs[3:3] = [("barrier", 1)]
        specs += [("barrier", 0), ("measure", 2, 0), ("measure", 0, 1), ("barrier", 2)]
        specs += [("measure", 0, 2), ("barrier", 0)]
    elif tail == "unrecorded_terminal":
        specs += [("mu", 1), ("measure", 0, 0), ("mu", 2), ("mu", 0), ("barrier", 1)]
    elif tail == "measure_then_other_qubit":
        # Qubit 2 is measured while qubits 0 and 1 still evolve: still terminal.
        specs = [("x", 2), ("measure", 2, 0), ("ry", 0, 0.7), ("cx", 0, 1), ("ry", 1, 1.9)]
    got = as_dict(exact_result(build_commands(n, specs), n))
    assert_same(got, numpy_born(n, specs))
    assert abs(sum(got.values()) - 1) <= ATOL


def test_pruned_keys_are_sorted_int64():
    n = 3
    result = exact_result(build_commands(n, PREFIX), n)
    assert result.n_qubits == n
    assert result.keys.dtype == np.int64
    assert list(result.keys) == sorted(numpy_born(n, PREFIX))


def test_each_outcome_below_the_cut_is_pruned_on_its_own():
    # sin²(θ/2) = 1e-4 on qubits 1-9 and 1.002e-4 on qubit 0: three-ones outcomes
    # sit at 0.9993e-12 without qubit 0 and 1.0013e-12 with it, either side of the cut.
    n = 10
    specs = [("ry", q, 2 * math.asin(math.sqrt(1.002e-4 if q == 0 else 1e-4))) for q in range(n)]
    probs = np.abs(numpy_state(n, specs)) ** 2
    pruned = probs[probs <= 1e-12]
    assert pruned.size == 932
    assert np.count_nonzero((probs > 1e-12) & (probs < 1.01e-12)) == 36
    got = as_dict(exact_result(build_commands(n, specs), n))
    assert_same(got, numpy_born(n, specs))
    # The kept probabilities are not renormalised: the shortfall is the pruned mass.
    assert 1 - sum(got.values()) == pytest.approx(pruned.sum(), abs=1e-14)


# ── true mid-circuit operations ─────────────────────────────────────────────


def _branch_commands():
    prelude = SimpleBlock(2)
    prelude.h(0)
    prelude.measure(0, 0)
    prelude.build()
    body = SimpleBlock(2)
    body.x(1)
    body.build()
    cond = ConditionalBlock(cbits=[0], values=[True], then_body=body)
    cond.build()
    cond.target_cbits = [0]
    composite = CompositeBlockBase(2)
    composite.add_child(prelude)
    composite.add_child(cond)
    composite.build()
    return composite.flatten(), 2


@pytest.mark.parametrize(
    "case",
    ["gate_after_recorded_measure", "gate_after_measure_and_barrier", "reset", "branch"],
)
def test_rejects_true_mid_circuit_operation(case):
    if case == "gate_after_recorded_measure":
        cmds, n = build_commands(2, [("h", 0), ("measure", 0, 0), ("x", 0)]), 2
    elif case == "gate_after_measure_and_barrier":
        specs = [("h", 0), ("measure", 0, 0), ("barrier", 0), ("cx", 1, 0)]
        cmds, n = build_commands(2, specs), 2
    elif case == "reset":
        cmds, n = [qx.Command(G.H, 0), qx.Command(G.Reset, 0)], 1
    else:
        cmds, n = _branch_commands()
    with pytest.raises(CapabilityError, match="exact_result needs"):
        exact_result(cmds, n)


@pytest.mark.parametrize(
    "spec, widest",
    [(("x", 3), 3), (("x", 40), 40), (("cx", 0, 3), 3), (("cx", 3, 0), 3), (("mu", 3), 3)],
    ids=["just_above", "far_above", "cx_target", "cx_control", "terminal_measure"],
)
def test_rejects_a_command_outside_the_register(spec, widest):
    # A fake simulator: QarpSimulator writes out of bounds on such a stream.
    fake = _FakeSimulator(np.array([1, 0, 0, 0, 0, 0, 0, 0]))
    cmds = build_commands(3, [("h", 0), spec])
    with pytest.raises(ValueError, match=f"qubit {widest}, outside n_qubits=3"):
        exact_result(cmds, 3, simulator=fake)
    assert fake.calls == []


# ── initial_state ───────────────────────────────────────────────────────────


def test_initial_state_matches_numpy():
    n = 3
    rng = np.random.default_rng(20261222)
    psi0 = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi0 /= np.linalg.norm(psi0)
    specs = PREFIX + [("measure", 0, 0), ("measure", 1, 1), ("measure", 2, 2)]
    got = as_dict(exact_result(build_commands(n, specs), n, initial_state=psi0))
    assert_same(got, numpy_born(n, specs, psi0))


def test_initial_state_is_lsb():
    # Amplitude on index 1 is qubit 0 set: X on qubit 0 returns it to |0⟩.
    psi0 = np.zeros(4, dtype=complex)
    psi0[1] = 1.0
    got = as_dict(exact_result(build_commands(2, [("x", 0)]), 2, initial_state=psi0))
    assert_same(got, {0: 1.0})


# ── simulator= ──────────────────────────────────────────────────────────────


def test_simulator_argument_is_used_with_measures_stripped():
    vector = np.array([0.6, 0, 0, 0.8j])
    fake = _FakeSimulator(vector)
    specs = [("h", 0), ("barrier", 1), ("cx", 0, 1), ("measure", 0, 0), ("measure", 1, 1)]
    got = as_dict(exact_result(build_commands(2, specs), 2, simulator=fake))
    assert_same(got, {0: 0.36, 3: 0.64})
    assert fake.calls == [([G.H, G.CX], 2, {})]


def test_simulator_receives_initial_state():
    psi0 = np.array([0, 1, 0, 0], dtype=complex)
    fake = _FakeSimulator(psi0)
    exact_result(build_commands(2, [("x", 0)]), 2, simulator=fake, initial_state=psi0)
    ((gates, n, kwargs),) = fake.calls
    assert gates == [G.X] and n == 2
    np.testing.assert_array_equal(kwargs["initial_state"], psi0)


def test_explicit_qarp_simulator_matches_default():
    n = 3
    got = as_dict(exact_result(build_commands(n, PREFIX), n, simulator=qx.QarpSimulator()))
    assert_same(got, numpy_born(n, PREFIX))


# ── QarpEngine at n_shots=EXACT ─────────────────────────────────────────────


def _prefix_block(n=3):
    block = SimpleBlock(n, name="prefix")
    for name, *args in PREFIX:
        getattr(block, name)(*args)
    block.build()
    return block


@pytest.mark.parametrize("measured", [None, (2, 0), (0,)])
def test_qarp_engine_exact_sampler_matches_numpy(measured):
    n = 3
    kwargs = {} if measured is None else {"measured_qubits": list(measured)}
    engine = QarpEngine()
    engine.build([Sampler(ket=_prefix_block(n), n_shots=qarp.EXACT, **kwargs)])
    (dist,) = engine.run()
    qubits = list(range(n)) if measured is None else list(measured)
    want: dict[tuple, float] = {}
    for k, p in numpy_born(n, PREFIX).items():
        key = tuple((k >> q) & 1 for q in qubits)
        want[key] = want.get(key, 0.0) + p
    got = {key: dist.get(key, 0.0) for key in set(want) | set(dist.keys())}
    assert_same(got, want)


def test_qarp_engine_exact_sampler_with_initial_state():
    n = 3
    rng = np.random.default_rng(20261223)
    psi0 = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi0 /= np.linalg.norm(psi0)
    engine = QarpEngine()
    engine.build([Sampler(ket=_prefix_block(n), n_shots=qarp.EXACT, initial_state=psi0)])
    (dist,) = engine.run()
    want = {
        tuple((k >> q) & 1 for q in range(n)): p for k, p in numpy_born(n, PREFIX, psi0).items()
    }
    got = {key: dist.get(key, 0.0) for key in set(want) | set(dist.keys())}
    assert_same(got, want)
