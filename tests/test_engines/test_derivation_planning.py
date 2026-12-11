"""Derivation planning (§14): which spans the planner derives, and at what level.

Oracles: the analytic images of basis states under the permutations built
here (modular addition, controlled flips), ``unitary_matrix()`` and the gate
path; spies on ``qx._permutation_table``, ``qx._local_unitary`` and the trial
say which spans were derived or tried."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import qarpx as qx
from qarp import _program
from qarp.blocks import (
    AnyBlock,
    CompositeBlock,
    ConditionalBlock,
    ControlledBlock,
    ModularMultiplicationBlock,
    QFTBlock,
    SimpleBlock,
)


def _random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    psi = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
    return psi / np.linalg.norm(psi)


class _Phases(SimpleBlock):
    """``P(2π·shift·2^j / 2^m)`` on qubit j: adds ``shift`` between a QFT and its dagger."""

    def __init__(self, n_qubits: int, shift: int, target_qubits=None):
        self.shift = shift
        super().__init__(n_qubits, target_qubits)

    def build_vanilla(self):
        m = self.n_qubits
        for j in range(m):
            self.p(j, 2 * np.pi * self.shift * (1 << j) / (1 << m))


class _GuardedPhases(SimpleBlock):
    """Guard ``5 + i`` adds ``shifts[i]`` to qubits 0–4 between a QFT and its
    dagger: one controlled phase per guard and bit, the guards never change."""

    def __init__(self, n_qubits: int, shifts: list[int], target_qubits=None):
        self.shifts = shifts
        super().__init__(n_qubits, target_qubits)

    def build_vanilla(self):
        for i, shift in enumerate(self.shifts):
            for j in range(5):
                self.cp(5 + i, j, 2 * np.pi * shift * (1 << j) / 32)


class _Flip(SimpleBlock):
    def build_vanilla(self):
        self.x(0)


class _Increment(SimpleBlock):
    """x → x + 1 mod 2^n on its register, as an mcx ladder."""

    def build_vanilla(self):
        for t in reversed(range(1, self.n_qubits)):
            self.mcx(*range(t), t)
        self.x(0)


class _Rotations(SimpleBlock):
    def build_vanilla(self):
        for q in range(self.n_qubits):
            self.ry(q, 0.1 + 0.2 * q)


class _Pair(SimpleBlock):
    """``CX(0, 1) · X(0)``."""

    def build_vanilla(self):
        self.cx(0, 1)
        self.x(0)


class _RootX(SimpleBlock):
    """``H S H``: a square root of X, phase-exact, and not a permutation."""

    def build_vanilla(self):
        self.h(0)
        self.s(0)
        self.h(0)


def _adder(m: int, shift: int, target_qubits: list[int]) -> CompositeBlock:
    """Draper's constant adder, x → x + shift mod 2^m: a permutation whose parts are not."""
    parts: list[AnyBlock] = [QFTBlock(m), _Phases(m, shift), QFTBlock(m).dagger()]
    return CompositeBlock(parts, n_qubits=m, target_qubits=target_qubits)


def _add(x: np.ndarray, qubits: list[int], shift: int, where=True) -> np.ndarray:
    """``x`` with the integer on ``qubits`` (LSB first) shifted, where ``where``."""
    value = np.zeros_like(x)
    for b, q in enumerate(qubits):
        value |= ((x >> q) & 1) << b
    value = (value + shift) % (1 << len(qubits))
    out = x.copy()
    for b, q in enumerate(qubits):
        out = (out & ~(1 << q)) | (((value >> b) & 1) << q)
    return np.where(where, out, x)


def _all_set(x: np.ndarray, qubits: list[int]) -> np.ndarray:
    return np.all([(x >> q) & 1 for q in qubits], axis=0).astype(bool)


def _assert_permutes(block, n: int, image: np.ndarray) -> None:
    psi = _random_state(n, 3)
    expected = np.zeros_like(psi)
    expected[image] = psi
    np.testing.assert_allclose(block.statevector(psi, structured=True), expected, atol=1e-12)


@pytest.fixture
def derived(monkeypatch) -> list[int]:
    """The width of every span ``qx._permutation_table`` derives."""
    widths: list[int] = []
    table = qx._permutation_table

    def spy(span, touched, *args):
        widths.append(len(touched))
        return table(span, touched, *args)

    monkeypatch.setattr(qx, "_permutation_table", spy)
    return widths


@pytest.fixture
def trials(monkeypatch) -> list[tuple[int, bool]]:
    """``(width, kept)`` for every trial the planner runs."""
    seen: list[tuple[int, bool]] = []
    trial = _program._Planner._trial

    def spy(self, entries):
        width = len({q for e in entries for c in self.commands[e[1] : e[2]] for q in c.qubits})
        found = trial(self, entries)
        seen.append((width, found is not None))
        return found

    monkeypatch.setattr(_program._Planner, "_trial", spy)
    return seen


@pytest.fixture
def dense_built(monkeypatch) -> list[int]:
    """The width of every matrix ``qx._local_unitary`` builds."""
    widths: list[int] = []
    unitary = qx._local_unitary

    def spy(span, touched):
        widths.append(len(touched))
        return unitary(span, touched)

    monkeypatch.setattr(qx, "_local_unitary", spy)
    return widths


# ── Phase 1: descend before deriving a wide span ────────────────────────────

_LOW = list(range(5))
_GUARDS = [4, 6, 7, 8, 9, 10, 11]


class _Idle(SimpleBlock):
    def build_vanilla(self):
        self.id(0)


def _wall(n: int, shift: int, idle: bool = False) -> CompositeBlock:
    """``A · F · A⁻¹``: subtract, flip qubit 5 when the sign bit and six
    guards are set, add back; 12 qubits touched, 6 changed.  ``idle`` puts
    an ``Id`` between the flip and the second adder."""
    flip = ControlledBlock(_Flip(1), len(_GUARDS), target_qubits=[*_GUARDS, 5])
    parts: list[AnyBlock] = [_adder(5, -shift, _LOW), flip]
    if idle:
        parts.append(_Idle(1, target_qubits=[3]))
    parts.append(_adder(5, shift, _LOW))
    return CompositeBlock(parts, n_qubits=n)


def _wall_image(x: np.ndarray, shift: int) -> np.ndarray:
    image = _add(x, _LOW, -shift)
    image ^= _all_set(image, _GUARDS).astype(np.int64) << 5
    return _add(image, _LOW, shift)


@pytest.mark.parametrize("idle", [False, True], ids=["plain", "with an Id"])
def test_a_wide_permutation_derives_only_its_children(derived, trials, idle):
    # 2^6 · 4^6 is within a 16-qubit register's work bound: without the trial
    # the 12-qubit span would be derived whole.  An Id keeps the trial.
    n, shift = 16, 11
    block = _wall(n, shift, idle).build()
    plan = _program.plan(block, n)
    assert plan is not None
    # The Id joins the first adder's table: the earlier side is tried first,
    # across the flip (qubits 4–11), and that adder covers qubit 3.
    assert plan.kinds() == ["permutation"] * 3
    # The 5-qubit adders inside the kept trial derive directly; the Id is
    # evaluated over the adder's qubits to join its table.
    assert 12 not in derived and derived.count(5) == 2 + idle
    assert trials == [(12, True)]
    _assert_permutes(block, n, _wall_image(np.arange(1 << n, dtype=np.int64), shift))


def test_a_wide_child_of_a_kept_trial_runs_its_own(trials):
    # The 12-qubit wall inside a 14-qubit span: two trials, the inner first.
    n, shift = 16, 11
    tail = _Increment(3, target_qubits=[12, 13, 0])
    block = CompositeBlock([_wall(n, shift), tail], n_qubits=n).build()
    plan = _program.plan(block, n)
    assert plan is not None
    assert plan.kinds() == ["permutation"] * 4
    assert trials == [(12, True), (14, True)]
    image = _add(_wall_image(np.arange(1 << n, dtype=np.int64), shift), [12, 13, 0], 1)
    _assert_permutes(block, n, image)


def test_a_span_evaluated_on_integers_is_one_table_without_a_trial(trials):
    # Two-gate classical children stay below MIN_SPAN_GATES; the span as a
    # whole evaluates on integers at its full width.
    n = 13
    pairs = [_Pair(2, target_qubits=[q, q + 1]) for q in range(n - 1)]
    block = CompositeBlock(pairs, n_qubits=n).build()
    plan = _program.plan(block, n)
    assert plan is not None
    assert plan.kinds() == ["permutation"]
    assert trials == []
    x = np.arange(1 << n, dtype=np.int64)
    image = x
    for q in range(n - 1):
        image = image ^ (((image >> q) & 1) << (q + 1))
        image = image ^ (1 << q)
    _assert_permutes(block, n, image)


def test_a_permutation_whose_parts_are_not_derives_at_its_own_level(derived, trials, dense_built):
    # QFT · guarded phases · QFT†, 11 qubits touched and 5 changed, one
    # power of two under a 14-qubit register's work bound.  At fusion width
    # 3 the QFT would be a dense kernel, so the trial aborts in _dense.
    n, shifts = 14, [9, 3, 30, 1, 17, 6]
    guards = list(range(5, 5 + len(shifts)))
    parts: list[AnyBlock] = [
        QFTBlock(5),
        _GuardedPhases(5 + len(shifts), shifts),
        QFTBlock(5, target_qubits=_LOW).dagger(),
    ]
    block = CompositeBlock(parts, n_qubits=n).build()
    plan = _program.plan(block, n, fusion_width=3)
    assert plan is not None
    assert plan.kinds() == ["permutation"]
    assert trials == [(11, False)]
    # The QFT is tried as a table, then aborts the trial before its matrix.
    assert derived == [5, 11] and dense_built == []
    x = np.arange(1 << n, dtype=np.int64)
    image = x
    for guard, shift in zip(guards, shifts, strict=True):
        image = _add(image, _LOW, shift, ((x >> guard) & 1).astype(bool))
    _assert_permutes(block, n, image)


def test_a_failed_trial_plans_the_children_as_before(monkeypatch, trials):
    # Rotations on 11 qubits abort the trial; the 12-qubit span is neither a
    # table nor a dense kernel, so the children are walked for real.
    n = 12
    parts: list[AnyBlock] = [_Rotations(11), _Increment(4, target_qubits=[11, 2, 7, 4])]
    block = CompositeBlock(parts, n_qubits=n).build()
    plan = _program.plan(block, n)
    assert plan is not None
    assert trials == [(12, False)]
    monkeypatch.setattr(_program._Planner, "_trial", lambda self, entries: None)
    assert plan.kinds() == _program.plan(block, n).kinds() == ["gates", "permutation"]
    psi = _random_state(n, 4)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        block.statevector(psi, structured=False),
        atol=1e-12,
    )


def test_a_ladder_in_a_trial_builds_no_matrix(trials, dense_built):
    # Two C-√X on one control would join a controlled-powers kernel; the
    # whole span is CX · MCX, which the span's own table covers.
    n = 12
    guards = list(range(2, 11))
    parts: list[AnyBlock] = [
        ControlledBlock(_RootX(1), 1, target_qubits=[0, 1]),
        ControlledBlock(_RootX(1), 1, target_qubits=[0, 1]),
        ControlledBlock(_Flip(1), len(guards), target_qubits=[*guards, 11]),
    ]
    block = CompositeBlock(parts, n_qubits=n).build()
    plan = _program.plan(block, n)
    assert plan is not None
    assert plan.kinds() == ["permutation"]
    assert trials == [(12, False)] and dense_built == []
    x = np.arange(1 << n, dtype=np.int64)
    image = x ^ ((x & 1) << 1)
    image ^= _all_set(image, guards).astype(np.int64) << 11
    _assert_permutes(block, n, image)


# ── Phase 2: classical glue joins the permutation that covers it ────────────


class _X(SimpleBlock):
    def build_vanilla(self):
        self.x(0)


@pytest.mark.parametrize("where", ["between", "before"])
def test_glue_joins_the_permutation_that_covers_it(monkeypatch, where):
    # X on qubit 1 does not commute with x → 7x mod 15, so composing in the
    # wrong order moves the state.  Rotations elsewhere stay gates.
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    n, low = 10, [0, 1, 2, 3]
    rotations = _Rotations(4, target_qubits=[6, 7, 8, 9])
    glue = _X(1, target_qubits=[1])
    if where == "between":
        parts: list[AnyBlock] = [
            ModularMultiplicationBlock(7, 15, target_qubits=low),
            glue,
            ModularMultiplicationBlock(7, 15, target_qubits=low),
            rotations,
        ]
    else:
        parts = [glue, ModularMultiplicationBlock(7, 15, target_qubits=low), rotations]
    block = CompositeBlock(parts, n_qubits=n).build()
    plan = _program.plan(block, n)
    assert plan is not None
    assert plan.kinds() == ["permutation", "gates"]
    psi = _random_state(n, 6)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


_SHIFT = (np.arange(16, dtype=np.int64) + 1) % 16  # x → x + 1 on qubits 0–3


@pytest.mark.parametrize("glue_first", [False, True], ids=["after", "before"])
def test_glue_composes_on_the_side_it_sits(glue_first):
    cmds = [qx.Command(qx.GateType.X, 2)]
    perm = _program.Permutation((0, 1, 2, 3), _SHIFT)
    glue = _program.Gates(0, 1)
    kernels = [glue, perm] if glue_first else [perm, glue]
    (out,) = _program._fold_classical(kernels, cmds)
    assert isinstance(out, _program.Permutation) and out.qubits == (0, 1, 2, 3)
    x = np.arange(16, dtype=np.int64)
    expected = ((x ^ 4) + 1) % 16 if glue_first else ((x + 1) % 16) ^ 4
    np.testing.assert_array_equal(out.table, expected)


def _fence(kind: str) -> list:
    if kind == "barrier":
        return [qx.Command(qx.GateType.Barrier, 2)]
    if kind == "measure":
        block = SimpleBlock(4)
        block.measure(2, 0)
        return list(block.build().flatten())
    if kind == "branch":
        body = SimpleBlock(3)
        body.x(2)
        cond = ConditionalBlock(cbits=[0], values=[True], then_body=body.build())
        return list(cond.build().flatten())
    return [qx.Command(qx.GateType.X, 5)]  # no permutation covers qubit 5


@pytest.mark.parametrize("kind", ["barrier", "measure", "branch", "uncovered"])
def test_glue_that_is_not_classical_or_not_covered_stays_gates(kind):
    cmds = _fence(kind)
    perm = _program.Permutation((0, 1, 2, 3), _SHIFT)
    kernels = [perm, _program.Gates(0, len(cmds))]
    out = _program._fold_classical(kernels, cmds)
    assert len(out) == 2 and out[0] is perm and out[1] is kernels[1]


@pytest.mark.parametrize("cover_after", [False, True], ids=["no cover", "cover after"])
def test_the_search_stops_at_a_kernel_that_does_not_cover_the_glue(cover_after):
    cmds = [qx.Command(qx.GateType.X, 1)]
    blocker = _program.Dense((1, 5), np.eye(4, dtype=complex))
    kernels: list = [_program.Permutation((0, 1, 2, 3), _SHIFT), blocker, _program.Gates(0, 1)]
    if cover_after:
        kernels.append(_program.Permutation((0, 1, 2, 3), _SHIFT))
    out = _program._fold_classical(kernels, cmds)
    if cover_after:
        assert [type(k) for k in out] == [
            _program.Permutation,
            _program.Dense,
            _program.Permutation,
        ]
        x = np.arange(16, dtype=np.int64)
        np.testing.assert_array_equal(out[2].table, ((x ^ 2) + 1) % 16)
    else:
        assert len(out) == 3 and out[2] is kernels[2]


# ── Phase 3: the derivation loop ────────────────────────────────────────────

_DERIVE_TIMING = textwrap.dedent(
    """
    import time
    import numpy as np
    import qarpx as qx
    # One group, |rest| = 8 (R² = 2^16): a CP-built CX chain over 0–7, eight
    # times, H(0) twice putting qubit 0 in the rest; qubit 8 is fixed and
    # only moved classically.
    cmds = [qx.Command(qx.GateType.X, 8), qx.Command(qx.GateType.H, 0), qx.Command(qx.GateType.H, 0)]
    for _ in range(8):
        for r in range(7):
            cmds += [qx.Command(qx.GateType.H, r + 1),
                     qx.Command(qx.GateType.CP, r, r + 1, np.pi),
                     qx.Command(qx.GateType.H, r + 1)]
    qubits = list(range(9))
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        assert qx._permutation_table(cmds, qubits, 10, 64) is not None
        best = min(best, time.perf_counter() - t0)
    print(best)
    """
)


def _derive_seconds(threads: "str | None") -> float:
    env = {k: v for k, v in os.environ.items() if k != "QARP_NUM_THREADS"}
    if threads is not None:
        env["QARP_NUM_THREADS"] = threads
    env["SKBUILD_EDITABLE_VERBOSE"] = "0"
    out = subprocess.run(
        [sys.executable, "-c", _DERIVE_TIMING], check=True, capture_output=True, text=True, env=env
    )
    return float(out.stdout.split()[-1])


@pytest.mark.bench
def test_a_one_group_derivation_is_not_slower_on_every_thread():
    # Per-gate threading inside the derivation cost 1.7–1.9x at R² = 2^16.
    serial = _derive_seconds("1")
    default = _derive_seconds(None)
    assert default <= 1.25 * serial, (default, serial)
