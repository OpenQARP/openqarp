import math

from qarp_extension_template import CrosstalkEngine

from qarp.algorithms import Sampler
from qarp.blocks import SimpleBlock
from qarp.testing import check_engine

# Checks the engine has nothing for: it provides no amplitudes, declares only
# COUNTS and sets no initial-state or host-statevector capability.
NOT_DECLARED = {
    "rejections: undeclared AMPLITUDES",
    "capabilities: initial_state",
    "capabilities: host statevector",
}


def test_conformance_noiseless():
    skipped = check_engine(lambda seed: CrosstalkEngine(0.0, seed=seed))
    assert set(skipped) == NOT_DECLARED | {"values: n_shots=EXACT", "values: StateVector overlap"}


def test_conformance_noisy():
    skipped = check_engine(lambda seed: CrosstalkEngine(0.05, seed=seed), noiseless=False)
    assert set(skipped) == NOT_DECLARED | {"values: analytic values"}


def test_spectator_z_error():
    # Qubit 0 is the spectator of CX(1, 2), and H Z H = X: P(qubit 0 = 1) = p.
    p, n_shots = 0.05, 20_000
    block = SimpleBlock(3, name="spectator")
    block.h(0)
    block.cx(1, 2)
    block.h(0)
    block.build()
    sampler = Sampler(ket=block, measured_qubits=[0])
    engine = CrosstalkEngine(p, seed=7, n_shots=n_shots)
    engine.build([sampler])
    (distribution,) = engine.run()
    assert abs(distribution.get((1,), 0.0) - p) <= 5 * math.sqrt(p * (1 - p) / n_shots)
