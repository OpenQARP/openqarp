"""``qx.PauliChannelTable``: per-instruction Pauli channels on ``QarpSimulator``.

Sampled checks use 20,000 shots and compare a probability at 5 binomial
standard deviations (0.018 at p = 1/2); certain outcomes compare exactly.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import qarpx as qx

N = 20_000
TOL = 0.018
G = qx.GateType


def one_qubit(rows):
    """Table from ``[(command, qubit, (px, py, pz)), ...]``."""
    command, qubit, probs = zip(*rows, strict=True) if rows else ((), (), ())
    return qx.PauliChannelTable(
        command=np.asarray(command, dtype=np.int64),
        qubit=np.asarray(qubit, dtype=np.int64),
        probs=np.asarray(probs, dtype=np.float64).reshape(-1, 3),
    )


def two_qubit(rows):
    """Table from ``[(command, (q0, q1), p15), ...]``."""
    command, qubits, probs = zip(*rows, strict=True)
    return qx.PauliChannelTable.two_qubit(
        command=np.asarray(command, dtype=np.int64),
        qubits=np.asarray(qubits, dtype=np.int64),
        probs=np.asarray(probs, dtype=np.float64),
    )


def p_bit(result, qubit):
    """Marginal P(qubit = 1) of a sampling result."""
    ones = sum(c for k, c in result.counts.items() if (k >> qubit) & 1)
    return ones / result.n_shots


def run(commands, n_qubits, table, *, noise=None, n_shots=N, seed=11):
    sim = qx.QarpSimulator(noise) if noise is not None else qx.QarpSimulator()
    return sim.run(commands, n_qubits, n_shots, seed, pauli_channels=table)


def flatten(blocks, n_qubits, n_cbits):
    root = qx.CompositeBlock(blocks, n_qubits=n_qubits)
    root.n_cbits = n_cbits
    root.build()
    return root.flatten()


# ── One-qubit rows ────────────────────────────────────────────────────────────


def test_row_after_x():
    """X|0> then the channel: P(1) = 1 - p_x - p_y.  Pins the probability
    mapping only; the H·H test pins placement, since every Pauli commutes
    with X up to phase."""
    px, py, pz = 0.1, 0.05, 0.2
    r = run([qx.Command(G.X, 0)], 1, one_qubit([(0, 0, (px, py, pz))]))
    assert p_bit(r, 0) == pytest.approx(1 - px - py, abs=TOL)


def test_row_between_hadamards():
    """H, channel, H: X is invisible on |+>, Y and Z flip the readout.  A row
    placed before the first H would give p_x + p_y = 0.15 instead."""
    px, py, pz = 0.05, 0.1, 0.4
    cmds = [qx.Command(G.H, 0), qx.Command(G.H, 0)]
    r = run(cmds, 1, one_qubit([(0, 0, (px, py, pz))]))
    assert p_bit(r, 0) == pytest.approx(py + pz, abs=TOL)


def test_spectator_row_flips_only_its_qubit():
    """A row on a qubit the command does not touch: P(spectator = 1) = p_x + p_y."""
    px, py, pz = 0.2, 0.15, 0.3
    cmds = [qx.Command(G.X, 0)]
    r = run(cmds, 2, one_qubit([(0, 1, (px, py, pz))]))
    assert p_bit(r, 1) == pytest.approx(px + py, abs=TOL)
    assert p_bit(r, 0) == 1.0


def test_two_rows_on_one_command_compose():
    """Two independent flips: P(flip) = p1 (1 - p2) + p2 (1 - p1)."""
    p1, p2 = 0.2, 0.3
    r = run([qx.Command(G.X, 0)], 1, one_qubit([(0, 0, (p1, 0, 0)), (0, 0, (p2, 0, 0))]))
    assert 1 - p_bit(r, 0) == pytest.approx(p1 * (1 - p2) + p2 * (1 - p1), abs=TOL)


def test_row_composes_with_noise_model():
    """A NoiseModel bit flip on X and a table flip on the same command."""
    p1, p2 = 0.15, 0.25
    noise = qx.make_bit_flip(p1, [G.X])
    r = run([qx.Command(G.X, 0)], 1, one_qubit([(0, 0, (p2, 0, 0))]), noise=noise)
    assert 1 - p_bit(r, 0) == pytest.approx(p1 * (1 - p2) + p2 * (1 - p1), abs=TOL)


def test_noise_model_channel_fires_before_the_rows():
    """Full damping on X, then a certain flip: all 1.  Reversed, all 0."""
    noise = qx.make_amplitude_damping(1.0, [G.X])
    r = run([qx.Command(G.X, 0)], 1, one_qubit([(0, 0, (1.0, 0, 0))]), noise=noise, n_shots=64)
    assert r.counts == {1: 64}


def test_noise_model_then_rows_statistically():
    """Damping gamma then a flip p after X|0>: P(1) = (1 - gamma)(1 - p) + gamma p
    = 0.62; the reverse order would give (1 - p)(1 - gamma) = 0.56."""
    gamma, p = 0.3, 0.2
    noise = qx.make_amplitude_damping(gamma, [G.X])
    r = run([qx.Command(G.X, 0)], 1, one_qubit([(0, 0, (p, 0, 0))]), noise=noise)
    assert p_bit(r, 0) == pytest.approx((1 - gamma) * (1 - p) + gamma * p, abs=TOL)


def test_row_after_reset_is_a_preparation_error():
    """H, Reset, channel: the reset gives |0>, so P(1) = p_x + p_y."""
    b = qx.SimpleBlock(1)
    b.h(0).reset(0)
    b.build()
    cmds = b.flatten()
    reset_at = [c.gate for c in cmds].index(G.Reset)
    px, py, pz = 0.2, 0.1, 0.3
    r = run(cmds, 1, one_qubit([(reset_at, 0, (px, py, pz))]))
    assert p_bit(r, 0) == pytest.approx(px + py, abs=TOL)


# ── Two-qubit order: superdense coding ────────────────────────────────────────

# Bell pairs (q0, a0) = (0, 2) and (q1, a1) = (1, 3); after decoding, a Pauli
# P on q_j reads out as: I -> nothing, X -> a_j = 1, Z -> q_j = 1, Y -> both.
_DECODED = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}  # Pauli -> (q bit, a bit)


@pytest.mark.parametrize("k", range(15))
def test_two_qubit_row_order_by_superdense_coding(k):
    """p[k] applies Pauli (k+1) & 3 to qubits[0] and ((k+1) >> 2) & 3 to qubits[1]."""
    encode = [
        qx.Command(G.H, 0),
        qx.Command(G.CX, 0, 2),
        qx.Command(G.H, 1),
        qx.Command(G.CX, 1, 3),
    ]
    decode = [
        qx.Command(G.CX, 0, 2),
        qx.Command(G.H, 0),
        qx.Command(G.CX, 1, 3),
        qx.Command(G.H, 1),
    ]
    p = np.zeros(15)
    p[k] = 1.0
    r = run(encode + decode, 4, two_qubit([(3, (0, 1), p)]), n_shots=64)
    (q0, a0), (q1, a1) = _DECODED[(k + 1) & 3], _DECODED[((k + 1) >> 2) & 3]
    assert r.counts == {q0 | q1 << 1 | a0 << 2 | a1 << 3: 64}


# ── Exact mixture over random circuits ────────────────────────────────────────

_PAULI = {1: G.X, 2: G.Y, 3: G.Z}


def _random_circuit(rng):
    cmds = []
    for _ in range(int(rng.integers(4, 9))):
        kind = rng.integers(5)
        q = int(rng.integers(3))
        if kind == 0:
            cmds.append(qx.Command(G.H, q))
        elif kind == 1:
            cmds.append(qx.Command(G.S, q))
        elif kind == 2:
            cmds.append(qx.Command(G.Rz, q, float(rng.uniform(0, 2 * np.pi))))
        else:
            a, b = (int(x) for x in rng.choice(3, size=2, replace=False))
            cmds.append(qx.Command(G.CX if kind == 3 else G.CZ, a, b))
    return cmds


def _random_rows(rng, n_commands):
    """Rows as ``(command, qubits, {pauli tuple: probability})``."""
    two = bool(rng.integers(2))
    rows = []
    for _ in range(int(rng.integers(1, 3 if two else 5))):
        n_paulis = 15 if two else 3
        p = rng.dirichlet(np.ones(n_paulis + 1))[:n_paulis] * rng.uniform(0.2, 1.0)
        p[rng.random(n_paulis) < 0.4] = 0.0
        qubits = tuple(int(x) for x in rng.choice(3, size=2 if two else 1, replace=False))
        rows.append((int(rng.integers(n_commands)), qubits, p))
    return two, rows


def _mixture(cmds, rows):
    """Exact output distribution: every pattern of fired Paulis, each run as
    explicit gates through the noiseless statevector."""
    sim = qx.QarpSimulator()
    choices = []
    for _, qubits, p in rows:
        outcomes = [((0,) * len(qubits), 1.0 - p.sum())]
        for j, pj in enumerate(p):
            code = j + 1
            paulis = (code & 3,) if len(qubits) == 1 else (code & 3, (code >> 2) & 3)
            outcomes.append((paulis, pj))
        choices.append([o for o in outcomes if o[1] > 0])
    probs = np.zeros(8)
    for pattern in itertools.product(*choices):
        weight = float(np.prod([w for _, w in pattern]))
        stream = []
        for i, cmd in enumerate(cmds):
            stream.append(cmd)
            for (command, qubits, _), (paulis, _) in zip(rows, pattern, strict=True):
                if command == i:
                    stream += [
                        qx.Command(_PAULI[a], q) for a, q in zip(paulis, qubits, strict=True) if a
                    ]
        probs += weight * np.abs(sim.statevector(stream, 3)) ** 2
    return probs


@pytest.mark.parametrize("seed", range(20))
def test_random_tables_match_exact_mixture(seed):
    """TVD <= 0.03 at 20,000 shots (Bretagnolle-Huber-Carol at delta = 1e-9: 0.026)."""
    rng = np.random.default_rng(seed)
    cmds = _random_circuit(rng)
    two, rows = _random_rows(rng, len(cmds))
    if two:
        table = two_qubit([(c, q, p) for c, q, p in rows])
    else:
        table = one_qubit([(c, q[0], p) for c, q, p in rows])
    r = run(cmds, 3, table, seed=seed + 1)
    sampled = np.zeros(8)
    for k, c in r.counts.items():
        sampled[k] = c / N
    assert 0.5 * np.abs(sampled - _mixture(cmds, rows)).sum() <= 0.03


# ── Classical control ─────────────────────────────────────────────────────────


def _branch_circuit():
    """Measure |0> on qubit 0 into cbit 0, then `if c0: X(1) else: Z(1)`."""
    meas = qx.MeasureBlock(qubit=0, cbit=0)
    meas.target_cbits = [0]
    cond = qx.conditional(
        cbits=[0], values=[True], then=lambda b: b.x(0), else_=lambda b: b.z(0), n_qubits=1
    )
    cond.target_cbits = [0]
    cond.target_qubits = [1]
    cmds = flatten([meas, cond], 2, 1)
    gates = [c.gate for c in cmds]
    return cmds, gates.index(G.X), gates.index(G.Z)


def test_row_in_a_branch_not_taken_has_no_effect():
    cmds, then_x, else_z = _branch_circuit()
    r = run(cmds, 2, one_qubit([(then_x, 1, (1.0, 0, 0))]), n_shots=64)
    assert p_bit(r, 1) == 0.0
    r = run(cmds, 2, one_qubit([(else_z, 1, (1.0, 0, 0))]), n_shots=64)
    assert p_bit(r, 1) == 1.0


# ── Inactive tables and determinism ───────────────────────────────────────────


def _mid_circuit():
    """H(0), measure into c0, H(1): takes the trajectory path on its own."""
    h = qx.SimpleBlock(2)
    h.h(0)
    h.build()
    meas = qx.MeasureBlock(qubit=0, cbit=0)
    meas.target_cbits = [0]
    tail = qx.SimpleBlock(2)
    tail.h(1)
    tail.build()
    return flatten([h, meas, tail], 2, 1)


@pytest.mark.parametrize("circuit", ["terminal", "mid-circuit"])
@pytest.mark.parametrize("noisy", [False, True], ids=["noiseless", "noise-model"])
@pytest.mark.parametrize("table", ["empty", "all-zero"])
def test_inactive_table_is_bit_identical_to_none(circuit, noisy, table):
    cmds = [qx.Command(G.H, 0), qx.Command(G.CX, 0, 1)] if circuit == "terminal" else _mid_circuit()
    noise = qx.make_depolarizing(0.1, [G.H, G.CX]) if noisy else None
    t = (
        one_qubit([])
        if table == "empty"
        else one_qubit([(0, 1, (0, 0, 0))]) + two_qubit([(0, (0, 1), np.zeros(15))])
    )
    a = run(cmds, 2, t, noise=noise, n_shots=500, seed=5)
    b = run(cmds, 2, None, noise=noise, n_shots=500, seed=5)
    assert a.counts == b.counts
    assert a.cbit_history == b.cbit_history


_THREAD_PROBE = """
import json, numpy as np, qarpx as qx
G = qx.GateType
cmds = [qx.Command(G.H, 0), qx.Command(G.CX, 0, 1), qx.Command(G.Rz, 1, 0.4), qx.Command(G.H, 1)]
t = qx.PauliChannelTable(
    command=np.array([0, 1, 3], dtype=np.int64),
    qubit=np.array([1, 0, 1], dtype=np.int64),
    probs=np.array([[0.1, 0.1, 0.1], [0.2, 0.0, 0.1], [0.0, 0.3, 0.0]]),
)
r = qx.QarpSimulator().run(cmds, 2, 256, 99, pauli_channels=t)
print(json.dumps(sorted(r.counts.items())))
"""


def test_seeded_run_is_independent_of_thread_count():
    """QARP_NUM_THREADS is read once per process, so each count runs in its own."""
    out = []
    for threads in ("1", "4"):
        env = {**os.environ, "QARP_NUM_THREADS": threads, "SKBUILD_EDITABLE_VERBOSE": "0"}
        res = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_THREAD_PROBE)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, res.stderr
        out.append(json.loads(res.stdout))
    assert out[0] == out[1]


# ── batch_run ─────────────────────────────────────────────────────────────────


def test_batch_run_shared_and_per_set_tables():
    """Rx(theta) then an X flip p: P(1) = p at theta = 0 and 1 - p at theta = pi."""
    cmds = [qx.Command(G.Rx, 0, qx.Param.symbol("t"))]
    sets = [{"t": 0.0}, {"t": float(np.pi)}]
    sim = qx.QarpSimulator()
    shared = sim.batch_run(cmds, 1, N, sets, 3, pauli_channels=[one_qubit([(0, 0, (0.2, 0, 0))])])
    assert [p_bit(r, 0) for r in shared] == pytest.approx([0.2, 0.8], abs=TOL)
    per_set = sim.batch_run(
        cmds,
        1,
        N,
        sets,
        3,
        pauli_channels=[one_qubit([(0, 0, (0.1, 0, 0))]), one_qubit([(0, 0, (0.3, 0, 0))])],
    )
    assert [p_bit(r, 0) for r in per_set] == pytest.approx([0.1, 0.7], abs=TOL)
    t = one_qubit([(0, 0, (0.1, 0, 0))])
    with pytest.raises(ValueError, match="pauli_channels"):
        sim.batch_run(cmds, 1, 8, sets + [{"t": 1.0}], 3, pauli_channels=[t, t])
    with pytest.raises(ValueError, match="pauli_channels"):
        sim.batch_run(cmds, 1, 8, sets, 3, pauli_channels=[])


def test_batch_run_validates_every_table_before_any_set_runs():
    """An invalid table for set 1 fails the call, naming the set, before set 0 runs."""
    cmds = [qx.Command(G.Rx, 0, qx.Param.symbol("t")), qx.Command(G.H, 0)]
    sets = [{"t": 0.0}, {"t": 1.0}]
    good, bad = one_qubit([(0, 0, (0.1, 0, 0))]), one_qubit([(5, 0, (0.1, 0, 0))])
    with pytest.raises(ValueError, match=r"^set 1: PauliChannelTable row \(command 5"):
        qx.QarpSimulator().batch_run(cmds, 1, 8, sets, 3, pauli_channels=[good, bad])


def test_empty_table_and_sum():
    """PauliChannelTable() is empty; sum(tables) concatenates."""
    t = one_qubit([(0, 0, (0.1, 0, 0))])
    assert len(qx.PauliChannelTable()) == 0
    assert len(sum([t, t, t])) == 3
    with pytest.raises(TypeError):
        1 + t  # type: ignore[operator]


# ── Validation ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "build, match",
    [
        (
            lambda: two_qubit([(0, (1, 1), np.full(15, 0.01))]),
            r"row \(command 0, qubits \[1, 1\]\).*differ",
        ),
        (lambda: one_qubit([(0, 0, (-0.1, 0, 0))]), r"row \(command 0, qubits \[0\]\).*>= 0"),
        (lambda: one_qubit([(0, 0, (np.nan, 0, 0))]), r"row \(command 0, qubits \[0\]\).*finite"),
        (lambda: one_qubit([(0, 0, (0.6, 0.5, 0))]), r"row \(command 0, qubits \[0\]\).*sum"),
        (lambda: one_qubit([(-1, 0, (0.1, 0, 0))]), r"command index -1"),
        (lambda: one_qubit([(0, -2, (0.1, 0, 0))]), r"qubit index -2"),
    ],
    ids=[
        "equal-qubits",
        "negative-p",
        "nan-p",
        "sum-above-one",
        "negative-command",
        "negative-qubit",
    ],
)
def test_build_rejects_invalid_rows(build, match):
    with pytest.raises(ValueError, match=match):
        build()


def test_float_index_array_is_a_type_error():
    with pytest.raises(TypeError):
        qx.PauliChannelTable(
            command=np.array([0.0]),
            qubit=np.array([0], dtype=np.int64),
            probs=np.array([[0.1, 0, 0]]),
        )
    with pytest.raises(TypeError):
        qx.PauliChannelTable.two_qubit(
            command=np.array([0], dtype=np.int64),
            qubits=np.array([[0.0, 1.0]]),
            probs=np.zeros((1, 15)),
        )


@pytest.mark.parametrize("p", [0.1, 0.0], ids=["active", "all-zero"])
@pytest.mark.parametrize(
    "where, match",
    [
        ("command-range", r"row \(command 9, qubits \[0\]\).*command index out of range"),
        ("qubit-range", r"row \(command 0, qubits \[2\]\).*qubit out of range"),
        ("after-measure", r"may not follow a Measure"),
        ("after-branch", r"may not follow a branch marker"),
    ],
)
def test_run_validates_every_row(p, where, match):
    cmds, then_x, _ = _branch_circuit()
    gates = [c.gate for c in cmds]
    command, qubit = {
        "command-range": (9, 0),
        "qubit-range": (0, 2),
        "after-measure": (gates.index(G.Measure), 0),
        "after-branch": (gates.index(G.BranchBegin), 0),
    }[where]
    with pytest.raises(ValueError, match=match):
        run(cmds, 2, one_qubit([(command, qubit, (p, 0, 0))]), n_shots=4)
