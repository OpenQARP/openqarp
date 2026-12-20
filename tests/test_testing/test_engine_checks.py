"""``qarp.testing.check_engine`` passes on the in-tree engines and fails on
each deliberately broken one.

Each broken engine violates one analytic value or one stated §20 rule; the
test asserts that the failure names both the check group and its clause.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import qarpx as qx
from qarp import EXACT, Consumes
from qarp.devices import Device, NoiseModel, get_nearest_neighbour_architecture
from qarp.engines import CudaqEngine, Engine, QarpEngine
from qarp.errors import CapabilityError
from qarp.testing import check_engine
from qarp.testing._engine_checks import _CLAUSES
from tests.minimal_engine import MinimalEngine

_ROOT = Path(__file__).resolve().parents[2]


# ── passes ─────────────────────────────────────────────────────────────────


@pytest.mark.filterwarnings("error")
def test_passes_on_noiseless_qarp_engine_without_warnings():
    skipped = check_engine(lambda seed: QarpEngine(seed=seed))
    # QarpEngine declares everything, so the rejection checks have nothing to try.
    assert skipped == (
        "rejections: n_shots=EXACT and requires_noiseless",
        "rejections: undeclared AMPLITUDES",
        "rejections: undeclared gradient method",
    )


def test_passes_on_noisy_qarp_engine():
    def make(seed):
        return QarpEngine(n_qubits=8, noise_model=NoiseModel.bit_flip(0.02), seed=seed)

    assert "values: analytic values" in check_engine(make, noiseless=False)


def test_passes_on_routed_qarp_engine():
    """A device wider than the block samples a wider register."""

    def make(seed):
        arch = get_nearest_neighbour_architecture(2, 2)
        return QarpEngine(device=Device(4, architecture=arch), seed=seed)

    assert "capabilities: initial_state" in check_engine(make)


def test_passes_at_many_shots():
    """The different-seeds floor shrinks with the shot count."""
    check_engine(lambda seed: QarpEngine(seed=seed), n_shots=100_000)


def test_passes_on_minimal_engine():
    assert "capabilities: host statevector" in check_engine(MinimalEngine)


def test_passes_on_cudaq_engine():
    try:
        CudaqEngine(target="qpp")
    except CapabilityError:
        pytest.skip("qarpx built without CUDA-Q")
    check_engine(lambda seed: CudaqEngine(target="qpp", seed=seed))


# ── broken engines ─────────────────────────────────────────────────────────


class _MSB(MinimalEngine):
    def _simulate(self, commands, n_qubits, n_shots, seed):
        sr = super()._simulate(commands, n_qubits, n_shots, seed)
        return qx.reindex_sampling_result(sr, list(reversed(range(n_qubits))))


class _FixedSeed(MinimalEngine):
    def _circuit_seed(self, ordinal):
        return 7 + 100_003 * ordinal


class _OneSeedPerCall(MinimalEngine):
    def _circuit_seed(self, ordinal):
        return super()._circuit_seed(0)


class _ReversedResults(MinimalEngine):
    def _circuit_results(self, compiled, params, ordinal, n_shots):
        return super()._circuit_results(compiled, params, ordinal, n_shots)[::-1]


class _SkippedConsumesGuard(MinimalEngine):
    def _validate_primitive(self, prim, shots_override=None):
        if prim.consumes is Consumes.COUNTS:
            super()._validate_primitive(prim, shots_override)


class _TransposedSweep(MinimalEngine):
    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
        rows = super()._sweep(primitives, compiled_per_prim, param_sets, shots_override)
        return [list(column) for column in zip(*rows, strict=True)]


class _DoubledAngle(MinimalEngine):
    def _circuit_results(self, compiled, params, ordinal, n_shots):
        doubled = {name: 2 * value for name, value in params.items()}
        return super()._circuit_results(compiled, doubled, ordinal, n_shots)


class _SharedSetSeeds(MinimalEngine):
    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
        return [
            super()._sweep(primitives, compiled_per_prim, [params], shots_override)[0]
            for params in param_sets
        ]


class _IgnoresShotsOverride(MinimalEngine):
    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
        return super()._sweep(primitives, compiled_per_prim, param_sets, None)


class _IgnoresInitialState(MinimalEngine):
    supports_initial_state = True


class _DropsCbits(MinimalEngine):
    """Claims cbit readout but returns results without the register."""

    supports_cbit_readout = True

    def _simulate(self, commands, n_qubits, n_shots, seed):
        result = super()._simulate(commands, n_qubits, n_shots, seed)
        return qx.SamplingResult(result.counts, result.n_shots, result.n_qubits)


class _ReversedCbits(MinimalEngine):
    supports_cbit_readout = True

    def _simulate(self, commands, n_qubits, n_shots, seed):
        r = super()._simulate(commands, n_qubits, n_shots, seed)
        if n_shots is EXACT or not r.n_cbits:
            return r
        return qx.SamplingResult(
            r.counts,
            r.n_shots,
            r.n_qubits,
            n_cbits=r.n_cbits,
            cbit_history=[row[::-1] for row in r.cbit_history],
        )


class _SweepDropsCbits(MinimalEngine):
    """Keeps the register in ``run()`` and loses it in a sweep."""

    supports_cbit_readout = True

    def __init__(self, seed=None, n_shots=10_000):
        super().__init__(seed=seed, n_shots=n_shots)
        self._sweeping = False

    def _simulate(self, commands, n_qubits, n_shots, seed):
        r = super()._simulate(commands, n_qubits, n_shots, seed)
        if not self._sweeping or n_shots is EXACT:
            return r
        return qx.SamplingResult(r.counts, r.n_shots, r.n_qubits)

    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
        self._sweeping = True
        try:
            return super()._sweep(primitives, compiled_per_prim, param_sets, shots_override)
        finally:
            self._sweeping = False


class _ReversedStatevector:
    def __init__(self):
        self._sim = qx.QarpSimulator()

    def statevector(self, commands, n_qubits, **kwargs):
        sv = np.asarray(self._sim.statevector(commands, n_qubits, **kwargs))
        return sv.reshape([2] * n_qubits).transpose().reshape(-1)


class _MSBHostSimulator(MinimalEngine):
    def _host_statevector_simulator(self, n_qubits):
        return _ReversedStatevector()


class _RunDropsParams(MinimalEngine):
    def _dispatch_one(self, prim, compiled, ordinal, params):
        return super()._dispatch_one(prim, compiled, ordinal, {})


class _NegatedSymbols(MinimalEngine):
    def _circuit_results(self, compiled, params, ordinal, n_shots):
        negated = {name: -value for name, value in params.items()}
        return super()._circuit_results(compiled, negated, ordinal, n_shots)


class _NoExactPath(MinimalEngine):
    def _simulate(self, commands, n_qubits, n_shots, seed):
        return self._sim.run(commands, n_qubits, n_shots, seed)


class _ReservedInstanceAttribute(MinimalEngine):
    def __init__(self, seed=None, n_shots=10_000):
        super().__init__(seed=seed, n_shots=n_shots)
        self._build_generation = 0


class _NoisyMinimal(MinimalEngine):
    """Correct: bit flips after every X, H and Ry, which cannot be switched off."""

    def __init__(self, seed=None, n_shots=10_000):
        super().__init__(seed=seed, n_shots=n_shots)
        self._sim = qx.QarpSimulator(
            qx.make_bit_flip(0.05, [qx.GateType.X, qx.GateType.H, qx.GateType.Ry])
        )

    @property
    def provides_amplitudes(self):
        return False


class _NoisyClaimsAmplitudes(_NoisyMinimal):
    @property
    def provides_amplitudes(self):
        return True


class _SeedPlusK(_NoisyMinimal):
    """Circuit k seeded seed + k: on a trajectory path it replays circuit
    k - 1's per-shot streams shifted by one shot."""

    def _circuit_seed(self, ordinal):
        return super()._circuit_seed(0) + ordinal


class _LostSeed(MinimalEngine):
    def __init__(self, seed=None, n_shots=10_000):
        self._seed = seed
        Engine.__init__(self, n_shots=n_shots)
        self._sim = qx.QarpSimulator()


@pytest.mark.parametrize(
    "engine_cls, group",
    [
        (_RunDropsParams, "shapes"),
        (_NegatedSymbols, "values"),
        (_NoExactPath, "values"),
        (_ReservedInstanceAttribute, "structure"),
        (_MSB, "values"),
        (_FixedSeed, "seeds"),
        (_OneSeedPerCall, "seeds"),
        (_ReversedResults, "values"),
        (_SkippedConsumesGuard, "rejections"),
        (_TransposedSweep, "shapes"),
        (_DoubledAngle, "values"),
        (_LostSeed, "structure"),
        (_SharedSetSeeds, "seeds"),
        (_IgnoresShotsOverride, "shapes"),
        (_IgnoresInitialState, "capabilities"),
        (_DropsCbits, "capabilities"),
        (_MSBHostSimulator, "capabilities"),
    ],
)
def test_fails_on_broken_engine(engine_cls, group):
    """Each break violates one analytic value or one stated rule."""
    with pytest.raises(AssertionError) as info:
        check_engine(engine_cls)
    message = str(info.value)
    assert f"[{group}:" in message
    assert f"conventions §20: {_CLAUSES[group]}" in message


@pytest.mark.parametrize("engine_cls", [_DropsCbits, _ReversedCbits, _SweepDropsCbits])
def test_a_wrong_register_fails_the_cbit_readout(engine_cls):
    with pytest.raises(AssertionError, match=r"\[capabilities: cbit readout\]"):
        check_engine(engine_cls)


def test_passes_on_a_third_party_engine_with_cbit_readout():
    class _ReadsCbits(MinimalEngine):
        supports_cbit_readout = True

    assert "capabilities: cbit readout" not in check_engine(_ReadsCbits)


def test_fails_under_python_dash_o():
    """Failures are raised explicitly, so ``-O`` cannot strip them."""
    script = textwrap.dedent(
        """
        from qarp.testing import check_engine
        from tests.test_testing.test_engine_checks import _LostSeed
        try:
            check_engine(_LostSeed)
        except AssertionError as exc:
            print("raised", exc)
        """
    )
    out = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert out.stdout.startswith("raised") and "[structure:" in out.stdout


def test_passes_on_noisy_third_party_engine():
    assert "values: analytic values" in check_engine(_NoisyMinimal, noiseless=False)


@pytest.mark.parametrize(
    "engine_cls, group", [(_NoisyClaimsAmplitudes, "rejections"), (_SeedPlusK, "seeds")]
)
def test_fails_on_broken_noisy_engine(engine_cls, group):
    with pytest.raises(AssertionError, match=rf"\[{group}:"):
        check_engine(engine_cls, noiseless=False)


def test_missing_exact_path_names_the_remedy():
    with pytest.raises(AssertionError, match="provides_amplitudes False"):
        check_engine(_NoExactPath)
