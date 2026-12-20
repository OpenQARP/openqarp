"""Iterative quantum phase estimation circuits on one ancilla (qubit 0).

Eigenphase convention as ``QPEBlock``: ``U|ψ⟩ = e^{2πiφ}|ψ⟩``.  Round ``r`` of
``m`` applies the controlled unitary ``2**(m-1-r)`` times and reads bit ``r``
of the phase label, least significant first, after the phase correction
:func:`iqpe_correction` removes the bits already read.  References: Kitaev,
arXiv:quant-ph/9511026; Dobšíček et al., Phys. Rev. A 76, 030306(R) (2007);
Griffiths and Niu, Phys. Rev. Lett. 76, 3228 (1996).
"""

import numbers
from copy import deepcopy
from math import isfinite, pi
from typing import Optional, Sequence

import qarpx as qx

from ..._structure import Repeat
from .._block import (
    AnyBlock,
    CompositeBlockBase,
    ConditionalBlock,
    ControlledBlock,
    MeasureBlock,
    ResetBlock,
    SimpleBlock,
)
from .readout_block import ReadoutBlock

# The dynamic circuit holds 2**n_bits - 1 controlled applications, so its
# memory grows with the unitary's gate count and doubles with every bit: about
# 3 GB at 20 bits for a single gate, and as much at 16 bits for 18 gates.
MAX_DYNAMIC_BITS = 20
# A float64 eigenphase carries 52 bits; past that the bits read are rounding.
MAX_LOOP_BITS = 52
# The controlled-powers kernel takes an unsigned 64-bit exponent.
MAX_POWER = 2**64 - 1


def iqpe_correction(bits: Sequence[int]) -> float:
    """Phase correction ``ω_r = -π · y / 2**r`` of round ``r = len(bits)``,
    where ``y`` is the label of the LSB-first ``bits`` already read.

    It is the sum of :func:`_bit_correction` over the set bits: the
    controlled-phase angles of the inverse QFT.
    """
    label = 0
    for s, bit in enumerate(bits):
        if bit not in (0, 1):
            raise ValueError(f"bits must be 0 or 1, got {bit!r} at position {s}")
        label |= int(bit) << s
    return -pi * label / 2 ** len(bits)


def _bit_correction(r: int, s: int) -> float:
    """Correction ``-π / 2**(r-s)`` in round ``r`` for a set earlier bit ``s``."""
    return -pi / 2 ** (r - s)


def validate_iqpe_blocks(state: AnyBlock, unitary: AnyBlock) -> int:
    """Validate the probe and the unitary and return the system register width."""
    if not isinstance(state, qx.Block):
        raise TypeError("state must be a Block instance")
    if not isinstance(unitary, qx.Block):
        raise TypeError("unitary must be a Block instance")
    if unitary.n_qubits < 1:
        raise ValueError("unitary must act on at least one qubit")
    if state.n_qubits != unitary.n_qubits:
        raise ValueError(
            f"state acts on {state.n_qubits} qubit(s) and unitary on "
            f"{unitary.n_qubits}; they must act on the same register"
        )
    return unitary.n_qubits


def validate_n_bits(n_bits: int, dynamic: bool) -> int:
    """Validate and return a positive number of phase bits (rejects ``bool``)
    within the mode's limit."""
    if isinstance(n_bits, bool) or not isinstance(n_bits, int):
        raise TypeError("n_bits must be an integer")
    if n_bits < 1:
        raise ValueError("n_bits must be positive")
    if dynamic and n_bits > MAX_DYNAMIC_BITS:
        raise ValueError(
            f"n_bits={n_bits} exceeds {MAX_DYNAMIC_BITS} for the dynamic circuit: it holds "
            "2**n_bits - 1 controlled applications, so its memory grows with the unitary's "
            f"gate count and doubles with each bit (about 3 GB at {MAX_DYNAMIC_BITS} bits for a "
            "single-gate unitary); use the classical loop"
        )
    if n_bits > MAX_LOOP_BITS:
        raise ValueError(
            f"n_bits={n_bits} exceeds {MAX_LOOP_BITS}: a float64 eigenphase carries "
            f"{MAX_LOOP_BITS} bits, and the bits past that are rounding"
        )
    return n_bits


def _ancilla_h(name: str) -> SimpleBlock:
    leaf = SimpleBlock(1, target_qubits=[0], name=name)
    leaf.h(0)
    return leaf.build()


def _controlled_unitary(unitary_built: AnyBlock, n_qubits: int, name: str) -> ControlledBlock:
    ctrl_u = ControlledBlock(unitary_built, num_controls=1, ctrl_state=[True], name=name)
    ctrl_u.build()
    ctrl_u.target_qubits = list(range(n_qubits))
    return ctrl_u


def _placed_state(state: AnyBlock, n_qubits: int) -> AnyBlock:
    # Placed on a copy, so the block's own state keeps its frame.
    placed = deepcopy(state.build())
    placed.target_qubits = list(range(1, n_qubits))
    return placed


def _conditional_phase(angle: float, cbit: int, name: str) -> ConditionalBlock:
    body = SimpleBlock(1, name="P")
    body.p(0, angle)
    cond = ConditionalBlock(cbits=[0], values=[True], then_body=body.build(), name=name).build()
    cond.target_qubits = [0]
    cond.target_cbits = [cbit]
    return cond


class IQPERoundBlock(CompositeBlockBase):
    """One round of iterative phase estimation on one ancilla (qubit 0).

    ``H`` on the ancilla, the probe on qubits ``1..n``, the controlled unitary
    applied ``power`` times, ``P(correction)`` (omitted when the correction is
    zero) and ``H`` on the ancilla, and (optionally) the ancilla readout into
    cbit 0.  The ancilla then reads 1
    with probability ``sin²(π·power·φ + correction/2)`` for an eigenphase
    ``φ``.  The unitary must be phase-exact: under control its global phase
    becomes a relative phase.  Caller-owned blocks are deep-copied and never
    built or moved.

    Args:
        state: Block preparing the probe on the system register.
        unitary: Block of the unitary, on the same register.
        power: Number of controlled-unitary applications, from 1 to
            ``2**64 - 1``.  Past about ``2**52`` the float64 rounding of the
            unitary, times the power, exceeds a radian of phase.
        correction: Concrete angle of the phase gate before the last ``H``.
        measure: Add the ancilla readout.
        target_qubits, name: see ``Block``.
    """

    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        power: int,
        correction: float = 0.0,
        *,
        measure: bool = True,
        target_qubits: Optional[list[int]] = None,
        name: str = "IQPERound",
    ) -> None:
        n_state = validate_iqpe_blocks(state, unitary)
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError("power must be an integer")
        if not 1 <= power <= MAX_POWER:
            raise ValueError(f"power must be between 1 and 2**64 - 1, got {power}")
        # A symbolic angle makes the part parametric, and the planner then
        # builds the whole controlled ladder instead of lowering it.
        if isinstance(correction, bool) or not isinstance(correction, numbers.Real):
            raise TypeError(f"correction must be a concrete angle, got {correction!r}")
        if not isfinite(correction):
            raise ValueError(f"correction must be a finite angle, got {correction!r}")
        self.state: AnyBlock = deepcopy(state)
        self.unitary: AnyBlock = deepcopy(unitary)
        self.power: int = power
        self.correction: float = float(correction)
        self.measure_at_end: bool = measure
        self._parts: Optional[list] = None
        super().__init__(n_qubits=1 + n_state, target_qubits=target_qubits, name=name)

    def structure(self) -> list:
        """Ancilla ``H``, the probe, the controlled unitary repeated ``power``
        times, ``P(correction)`` and ``H`` on the ancilla, and the readout
        (§13).  Builds only its parts, once."""
        if self._parts is not None:
            return self._parts
        parts: list = [
            _ancilla_h("AncillaH"),
            _placed_state(self.state, self.n_qubits),
            Repeat(_controlled_unitary(self.unitary.build(), self.n_qubits, "C-U"), self.power),
        ]
        closing = SimpleBlock(1, target_qubits=[0], name="CorrectionH")
        if self.correction != 0.0:
            closing.p(0, self.correction)
        closing.h(0)
        parts.append(closing.build())
        if self.measure_at_end:
            parts.append(ReadoutBlock(1, target_qubits=[0], name="AncillaMeas").build())
        self._parts = parts
        return parts

    def build_vanilla(self) -> None:
        for part in self.structure():
            if isinstance(part, Repeat):
                for _ in range(part.count):
                    self.add_child(part.block)
            else:
                self.add_child(part)


class IQPEBlock(CompositeBlockBase):
    """Iterative phase estimation as one dynamic circuit on one ancilla (qubit 0).

    The probe is prepared once on qubits ``1..n``.  Round ``r`` of ``n_bits``
    applies ``H`` on the ancilla, the controlled unitary ``2**(n_bits-1-r)``
    times, ``P(-π/2**(r-s))`` conditioned on each earlier cbit ``s``, ``H``,
    and measures the ancilla into cbit ``r``; the ancilla is reset between
    rounds.  The register read LSB-first is the phase label, and its shot
    distribution is the textbook QPE distribution (the semiclassical inverse
    QFT of Griffiths and Niu).  ``n_cbits == n_bits``, at most 20: the circuit
    holds ``2**n_bits - 1`` controlled applications.  The unitary must be
    phase-exact.  Caller-owned blocks are deep-copied and never built or moved.

    Args:
        state: Block preparing the probe on the system register.
        unitary: Block of the unitary, on the same register.
        n_bits: Positive number of phase bits.
        target_qubits, name: see ``Block``.
    """

    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        n_bits: int,
        *,
        target_qubits: Optional[list[int]] = None,
        name: str = "IQPE",
    ) -> None:
        n_state = validate_iqpe_blocks(state, unitary)
        self.n_bits: int = validate_n_bits(n_bits, dynamic=True)
        self.state: AnyBlock = deepcopy(state)
        self.unitary: AnyBlock = deepcopy(unitary)
        super().__init__(n_qubits=1 + n_state, target_qubits=target_qubits, name=name)

    # No structure(): the planner refuses a measurement outside the last part.
    def build_vanilla(self) -> None:
        n, m = self.n_qubits, self.n_bits
        ctrl_u = _controlled_unitary(self.unitary.build(), n, "C-U")
        self.add_child(_placed_state(self.state, n))
        for r in range(m):
            self.add_child(_ancilla_h(f"AncillaH@r{r}"))
            for _ in range(2 ** (m - 1 - r)):
                self.add_child(ctrl_u)
            for s in range(r):
                self.add_child(_conditional_phase(_bit_correction(r, s), s, f"P@r{r}c{s}"))
            self.add_child(_ancilla_h(f"H@r{r}"))
            # Siblings get disjoint cbit ranges unless aliased onto the register.
            measure = MeasureBlock(0, 0, name=f"Measure@r{r}").build()
            measure.target_cbits = [r]
            self.add_child(measure)
            if r < m - 1:
                self.add_child(ResetBlock(0, name=f"Reset@r{r}").build())
