"""Iterative quantum phase estimation on one ancilla."""

from copy import deepcopy
from typing import Optional, Self, Sequence, cast

import numpy as np

from ..._sampling_distribution import SamplingDistribution
from ...blocks import AnyBlock
from ...blocks._primitives.iqpe_block import (
    IQPEBlock,
    IQPERoundBlock,
    iqpe_correction,
    validate_iqpe_blocks,
    validate_n_bits,
)
from ...endianness import bits_to_label
from ...engines import Engine
from .._primitives import PrimitiveAlgorithm, Sampler
from .composite_algorithm import CompositeAlgorithm


def _majority(p1: float) -> int:
    """The round's bit: 1 iff outcome 1 has probability above 1/2, so an exact
    tie reads 0."""
    return 1 if p1 > 0.5 else 0


class IQPE(CompositeAlgorithm):
    r"""Iterative quantum phase estimation: ``n_bits`` bits of an eigenphase,
    one per round, on a single ancilla.

    With ``U|ψ⟩ = e^{2πiφ}|ψ⟩``, round ``r`` applies the controlled ``U``
    ``2**(n_bits-1-r)`` times and reads bit ``r`` of the label
    ``y = Σ_r b_r 2**r``, least significant first, after a phase correction
    removing the bits already read; the estimate is ``y / 2**n_bits``.  Both
    modes record ``phase``, ``phase_bin`` and ``bits``.

    **Classical loop** (default).  Each round is its own circuit, built from
    the outcomes of the rounds before it, and its bit is the majority vote
    over that round's shots (1 iff outcome 1 has probability above 1/2), so
    ``n_shots`` is per round.  Under ``n_shots=qarp.EXACT`` an eigenstate
    gives the grid point circularly nearest ``φ`` (either neighbour at an
    exact tie).  Every round prepares the probe afresh, so its bit is a vote
    over the probe's eigenphases weighted by their overlaps: the probe must be
    an eigenstate of ``U``, or overlap one dominantly, or the estimate can lie
    far from every eigenphase.  A wrong vote in an early round corrupts every
    later bit, so the error is not bounded by that bit's weight; an odd
    ``n_shots`` avoids ties.  A seeded engine draws the same random stream in
    every round, so shot noise is correlated between rounds and a run with few
    shots fails at another rate than with independent rounds.  The rounds are
    compiled in ``run()``, which rebuilds the engine every round and so
    replaces anything built on it before.  At most 52 bits, the precision of a
    float64 phase; at the last few bits a phase within a few percent of a grid
    cell from a midpoint can read as the farther neighbour, and the rounding of
    a ``U`` of hundreds of gates or more can cost those bits.  Many bits need a
    ``U`` on at most 12 qubits, and are cheap up to about 8: each round's
    kernel squares the ``2**n × 2**n`` matrix once per bit of its power.  A
    wider one repeats its power copy by copy, unless ``U`` lies within its
    rounding of a permutation and is snapped to it, so a phase within that
    rounding reads as 0.
    Results: ``round_distributions``, ``round_probabilities``.

    **Dynamic circuit** (``dynamic=True``).  One :class:`IQPEBlock`: the
    ancilla is measured, reset and reused, and the corrections are
    classically conditioned.  Every shot is a complete run, and the shot
    distribution over labels is that of textbook QPE, so a probe that is not
    an eigenstate reads each eigenphase with its overlap weight.  The
    estimate is the most frequent label (the smaller on a tie).  Needs finite
    shots and an engine with ``supports_cbit_readout`` (``QarpEngine`` in tree);
    the circuit is compiled in ``build()``, where a capability error surfaces,
    and ``run()`` raises if another algorithm has rebuilt the engine since.
    At most 20 bits: the circuit holds ``2**n_bits - 1`` controlled
    applications, so its memory grows with the gate count of ``U`` and doubles
    with every bit.  A ``U`` of 18 gates takes about 3 GB at 16 bits.
    Results: ``distribution``, ``result_probability``.

    References: Kitaev, arXiv:quant-ph/9511026; Dobšíček, Johansson,
    Shumeiko and Wendin, Phys. Rev. A 76, 030306(R) (2007); Griffiths and
    Niu, Phys. Rev. Lett. 76, 3228 (1996).

    Args:
        state: Block preparing the probe on the system register.
        unitary: Phase-exact block of ``U`` on the same register; under
            control its global phase becomes a relative phase.
        n_bits: Positive number of phase bits.
        dynamic: Run one dynamic circuit instead of the classical loop.
        primitive: Sampling primitive.  Defaults to a private ``Sampler``;
            its readout fields are set by ``build()``.
        engine: Execution engine.
    """

    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        n_bits: int,
        *,
        dynamic: bool = False,
        primitive: Optional[PrimitiveAlgorithm] = None,
        engine: Optional[Engine] = None,
    ) -> None:
        self.n_state_qubits = validate_iqpe_blocks(state, unitary)
        self._n_bits = validate_n_bits(n_bits, dynamic=dynamic)
        if primitive is None:
            primitive = Sampler()
        elif not isinstance(primitive, Sampler):
            raise TypeError("IQPE requires a Sampler primitive")
        if primitive.initial_state is not None:
            raise ValueError("IQPE requires the sampler initial_state to be None")
        super().__init__(primitive=primitive, engine=engine)

        self.state = deepcopy(state)
        self.unitary = deepcopy(unitary)
        self._dynamic = dynamic
        self._built = False
        self.bits: Optional[tuple[int, ...]] = None
        self.phase_bin: Optional[int] = None
        self.phase: Optional[float] = None
        self.round_distributions: Optional[tuple[SamplingDistribution, ...]] = None
        self.round_probabilities: Optional[tuple[float, ...]] = None
        self.distribution: Optional[SamplingDistribution] = None
        self.result_probability: Optional[float] = None

    @property
    def dynamic(self) -> bool:
        """Whether this runs the dynamic circuit; fixed at construction."""
        return self._dynamic

    @property
    def n_bits(self) -> int:
        """Number of phase bits; fixed at construction."""
        return self._n_bits

    def _clear(self) -> None:
        self.bits = None
        self.phase_bin = None
        self.phase = None
        self.round_distributions = None
        self.round_probabilities = None
        self.distribution = None
        self.result_probability = None

    def build(self) -> Self:
        """Build the probe and the unitary once.  Classical loop: set the
        sampler to read the ancilla; the rounds are built in ``run()``, from
        earlier outcomes.  Dynamic: compile the one circuit, read from the
        classical register."""
        # A build that raises leaves nothing to run and no earlier result.
        self._built = False
        self._clear()
        for role, block in (("state", self.state), ("unitary", self.unitary)):
            symbols = block.build().free_symbols()
            if symbols:
                raise ValueError(
                    f"IQPE needs a bound {role}: it has free symbols {symbols}, "
                    "and run() takes no parameters"
                )
        sampler = cast(Sampler, self.primitive)
        if isinstance(sampler.n_shots, (int, np.integer)) and sampler.n_shots < 1:
            raise ValueError(f"IQPE needs at least one shot, got n_shots={sampler.n_shots}")
        if self._dynamic:
            sampler.measured_qubits = None
            sampler.measured_cbits = list(range(self.n_bits))
            sampler.ket = IQPEBlock(self.state, self.unitary, self.n_bits).build()
            self.engine.build([sampler])
        else:
            sampler.measured_cbits = None
            sampler.measured_qubits = [0]
        self._built = True
        return self

    def run(self) -> float:
        """Run the rounds and return the phase estimate ``y / 2**n_bits``."""
        if not self._built:
            raise ValueError("IQPE not built. Call build() before run().")
        self._clear()
        sampler = cast(Sampler, self.primitive)
        if self._dynamic:
            # Another algorithm built on this engine since build() replaces
            # its primitives: run() would execute that algorithm's circuits.
            built = self.engine._primitives
            if len(built) != 1 or built[0] is not sampler:
                raise ValueError(
                    "the engine was rebuilt by another algorithm after IQPE.build(); "
                    "call build() again, or give each algorithm its own engine"
                )
            self.distribution = cast(SamplingDistribution, self.engine.run()[0])
            modal, self.result_probability = self.distribution.most_likely()
            return self._record(modal)
        bits: list[int] = []
        distributions: list[SamplingDistribution] = []
        probabilities: list[float] = []
        for r in range(self.n_bits):
            sampler.ket = IQPERoundBlock(
                self.state,
                self.unitary,
                2 ** (self.n_bits - 1 - r),
                iqpe_correction(bits),
            )
            self.engine.build([sampler])
            distribution = cast(SamplingDistribution, self.engine.run()[0])
            if not len(distribution):
                raise ValueError(f"round {r} drew no shots, so it has no bit to read")
            # A distribution lists only outcomes it saw (an exact one prunes below 1e-12).
            p1 = distribution.get((1,), 0.0)
            bits.append(_majority(p1))
            distributions.append(distribution)
            probabilities.append(p1)

        self.round_distributions = tuple(distributions)
        self.round_probabilities = tuple(probabilities)
        return self._record(bits)

    def _record(self, bits: Sequence[int]) -> float:
        self.bits = tuple(int(b) for b in bits)
        self.phase_bin = bits_to_label(self.bits)
        self.phase = self.phase_bin / 2**self.n_bits
        return self.phase
