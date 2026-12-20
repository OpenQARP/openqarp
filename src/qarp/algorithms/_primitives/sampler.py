"""``Sampler`` primitive — consumes a :class:`qarp.blocks.AnyBlock` and returns
a :class:`~qarp.SamplingDistribution`: probabilities normalised by n_shots,
keyed by LSB-first bit tuples over the measured qubits, or over the read cbits
of the end-of-shot classical register.
"""

import operator
from collections.abc import Mapping, Set
from typing import Optional, Sequence, Union

from ..._sampling_distribution import (
    SamplingDistribution,
    distribution_from_cbits,
    distribution_from_result,
)
from ..._types import Shots
from ...blocks import AnyBlock
from .primitive_algorithm import PrimitiveAlgorithm
from .target import Target


def _cbit_index(cbit) -> int:
    if isinstance(cbit, bool):
        raise TypeError(f"measured_cbits takes cbit indices, got {cbit!r}")
    index = operator.index(cbit)
    if index < 0:
        raise ValueError(f"measured_cbits takes non-negative cbit indices, got {index}")
    return index


class Sampler(PrimitiveAlgorithm):
    """qarpx-backed sampling primitive.

    Args:
        ket: Block to execute.
        n_shots: Number of measurement shots (default: use engine default).
            ``qarp.EXACT`` returns the exact Born distribution ``|ψ|²`` — note:
            probabilities, not amplitudes (phases are discarded; raw
            amplitudes are simulator internals, ``sim.statevector``).
        measured_qubits: Qubit indices whose outcomes appear in the output
            tuple.  Defaults to ``range(ket.n_qubits)``.  Non-measured
            qubits are marginalised out by summing probabilities over their
            bit values.
        initial_state: Optional LSB-indexed amplitudes seeding the register
            instead of ``|0…0⟩`` (length ``2**n_qubits``, unit norm within
            ``1e-10`` — ``ValueError`` at run otherwise).  Needs an engine
            with ``supports_initial_state``; others raise ``CapabilityError``
            at build.  Mutable
            between runs for step → snapshot → re-seed loops.
        measured_cbits: Classical bits to read instead of qubits: the result
            is the distribution of the end-of-shot classical register on
            these cbits, key position ``i`` holding ``measured_cbits[i]``.
            ``Reset`` never writes a cbit, so a measured-then-reset qubit is
            read here.  Finite shots only, on an engine with
            ``supports_cbit_readout`` (``QarpEngine`` in tree); exclusive
            with ``measured_qubits``.
    """

    supported_targets = frozenset({Target.SAMPLING})
    accepts_initial_state = True
    _measured_cbits: Optional[list[int]] = None
    _supports_exact: bool = True

    def __init__(
        self,
        ket: Optional[AnyBlock] = None,
        n_shots: Optional[Union[int, Shots]] = None,
        measured_qubits: Optional[list[int]] = None,
        initial_state=None,
        measured_cbits: Optional[Sequence[int]] = None,
    ):
        super().__init__(ket=ket, n_shots=n_shots, target=Target.SAMPLING)
        self.measured_qubits = measured_qubits
        self.measured_cbits = measured_cbits
        self._check_readout()
        self.initial_state = initial_state
        self.result: Optional[SamplingDistribution] = None

    @property
    def measured_cbits(self) -> Optional[list[int]]:
        return self._measured_cbits

    @measured_cbits.setter
    def measured_cbits(self, value: Optional[Sequence[int]]) -> None:
        if value is not None:
            # Key position i is cbit value[i], so the order must be the caller's.
            if isinstance(value, (Set, Mapping)):
                raise TypeError(
                    "measured_cbits must be an ordered sequence of cbit indices, "
                    f"not a {type(value).__name__}"
                )
            value = [_cbit_index(c) for c in value]
            if not value:
                raise ValueError("measured_cbits must name at least one cbit")
        self._measured_cbits = value

    @property
    def supports_exact(self) -> bool:
        # An exact result carries no classical register.  Derived, not
        # stored, so a value assigned at any time outlives the readout.
        return self._supports_exact and self._measured_cbits is None

    @supports_exact.setter
    def supports_exact(self, value: bool) -> None:
        self._supports_exact = bool(value)

    def _check_readout(self) -> None:
        if self.measured_qubits is not None and self.measured_cbits is not None:
            raise ValueError(
                "Sampler reads measured_qubits or measured_cbits, not both; a build "
                "fills measured_qubits with every qubit, so set it to None to read cbits."
            )

    def circuits(self) -> list:
        if self.ket is None:
            raise ValueError("Sampler requires a ket Block.")
        # Both fields are public and assigned after construction by composites.
        self._check_readout()
        # The ket is itself a Block, so it is this sampler's sole circuit.
        self.n_qubits = self.ket.n_qubits
        if self.measured_qubits is None and self.measured_cbits is None:
            self.measured_qubits = list(range(self.n_qubits))
        return [self.ket]

    def run(self, results: list) -> SamplingDistribution:
        """Marginal of the first result (``qx.SamplingResult``, or the
        duck-typed ``ExactResult`` under ``n_shots=qarp.EXACT``) on
        ``measured_qubits``, or its classical register on ``measured_cbits``."""
        sr = results[0]
        self._check_readout()
        if self.measured_cbits is not None:
            self.result = distribution_from_cbits(sr, self.measured_cbits)
        else:
            self.result = distribution_from_result(sr, self.measured_qubits or range(sr.n_qubits))
        return self.result
