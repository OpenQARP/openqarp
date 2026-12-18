# Iterative quantum phase estimation with a classical-loop and a dynamic-circuit mode

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-11
**Tier:** Structural
**Branch:** feature/iqpe
**Green-lit:** 2026-12-11, plan blob 093af0276f9912f0a3f9f4e5c079224384fe4074
**Scope:**
- New: `src/qarp/blocks/_primitives/iqpe_block.py`,
  `src/qarp/algorithms/_composite/iqpe.py`,
  `tests/test_blocks/test_primitives/test_iqpe_block.py`,
  `tests/test_algorithms/test_composite/test_iqpe.py`,
  `tests/test_algorithms/test_primitives/test_sampler_cbits.py`,
  `examples/algorithms/composite/mwe_iqpe.ipynb`,
  `docs/contributions/iqpe_plan.md`
- Modified: `src/qarp/algorithms/_primitives/sampler.py`,
  `src/qarp/algorithms/_primitives/primitive_algorithm.py`,
  `src/qarp/_sampling_distribution.py`,
  `src/qarp/engines/_engine.py`, `src/qarp/engines/_qarp_engine.py`,
  `src/qarp/engines/_runnable.py`,
  `src/qarp/blocks/_primitives/__init__.py`, `src/qarp/blocks/__init__.py`,
  `src/qarp/algorithms/_composite/__init__.py`,
  `src/qarp/algorithms/__init__.py`,
  `tests/strategies.py` (`EXCLUDED` entries for both blocks),
  `tests/test_blocks/test_structure.py` (`DECLARING` entry for
  `IQPERoundBlock`),
  `tests/test_sampling_distribution.py`,
  `tests/test_engines/test_capability_validation.py`,
  `docs/contracts/qarp_conventions.md` (§14 *One result contract*, capability
  list; §13 and §14 *Structured execution* in review, §20 at the merge, see
  the Deviations log), `docs/source/algorithms.rst`, `docs/source/blocks.rst`,
  `docs/source/errors.rst` (capability table),
  `docs/source/tutorial.rst` (phase-estimation table),
  `docs/source/configuration.rst` (structured-execution paragraph; declared
  in the Deviations log), `CHANGELOG.md`,
  `docs/contributions/README.md` (index row)
- Added in review (declared in the Deviations log):
  `src/qarpx/src/simulator/program.cpp`,
  `src/qarpx/include/qarpx/simulator/program.h`,
  `src/qarpx/python/bindings.cpp`, `src/qarpx/python/qarpx.pyi`,
  `src/qarp/_abi.py`, `src/qarp/_program.py`,
  `src/qarpx/tests/test_program_kernels.cpp`,
  `tests/test_algorithms/test_composite/test_montecarlo_gpu.py` (pins the
  ABI number), `tests/test_engines/test_structured_execution.py`
- Added at the merge with the extension contract (declared in the Deviations
  log): `src/qarp/testing/_engine_checks.py`,
  `tests/test_testing/test_engine_checks.py`,
  `tests/test_engines/test_extension_contract.py`,
  `docs/source/extensions.rst`
- Added in the second review (declared in the Deviations log):
  `docs/source/engines.rst`, `docs/contributions/to_do.md`
- Untouched: `docs/api/*.rst` are `automodule` pages and need no edit.

---

## Why

OpenQARP estimates eigenphases with textbook QPE (`QPE`, `QPEBlock`), which
needs one ancilla per bit of precision and an inverse QFT over them.  Iterative
phase estimation reads the same `m` bits with a single ancilla, one bit per
round, and replaces the inverse QFT by single-qubit phase corrections computed
from the bits already read (Kitaev, arXiv:quant-ph/9511026; Dobšíček, Johansson,
Shumeiko and Wendin, Phys. Rev. A 76, 030306(R) (2007)).  That is the form
early fault-tolerant hardware runs: `n + 1` qubits instead of `n + m`, and no
two-qubit gates between ancillas.

Two execution models are in use, and the library offers both from the start:

- **Classical loop** (default).  `m` separate circuits; each round's correction
  angle is computed on the host from the bits of earlier rounds, and each bit
  is the majority vote over that round's shots.  Runs on every engine.
- **Dynamic circuit** (`dynamic=True`).  One circuit: the ancilla is measured
  mid-circuit, reset and reused, and the corrections are classically
  conditioned phase gates.  Every shot is a complete IQPE run, and the shot
  distribution over `m`-bit labels is exactly the textbook-QPE distribution
  (the semiclassical QFT of Griffiths and Niu, Phys. Rev. Lett. 76, 3228
  (1996)).  It needs mid-circuit measurement, reset and feed-forward
  (`QarpEngine` trajectory path).

The dynamic mode reads its bits from the classical register, because the reset
ancilla no longer holds them.  `Sampler` returns final qubit counts only, so
this plan extends `Sampler` to read the classical register.  That edits the
Sampler result contract (§14), which is why the tier is Structural.

## Design

### Index convention

Eigenphase convention as `QPE`: `U|ψ⟩ = e^{2πiφ}|ψ⟩`, `φ ∈ [0, 1)`.  Write
`φ ≈ 0.j_1 j_2 … j_m` in binary, `j_1` the most significant bit.

Rounds run in execution order `r = 0 … m-1`.  Round `r` reads bit
`b_r = j_{m-r}`, so rounds go from the least to the most significant bit and
the bits come out LSB-first, which is the repository's bit order (§1):

- the phase label is `y = Σ_r b_r 2^r`, the phase estimate `y / 2^m`;
- in the dynamic mode, round `r` writes cbit `r`, so the classical register
  read LSB-first is the label directly.

Round `r`:

1. `H` on the ancilla;
2. controlled-`U` applied `2^{m-1-r}` times (round 0 uses the largest power
   `U^{2^{m-1}}`), giving ancilla phase `2^{m-1-r} φ mod 1`, which is
   `0.b_r b_{r-1} … b_0` when `φ` has an exact `m`-bit expansion and
   approximately that otherwise;
3. phase correction `P(ω_r)` on the ancilla, with
   `ω_r = -2π Σ_{s<r} b_s / 2^{r-s+1} = -π · y_{<r} / 2^r`, where `y_{<r}` is
   the label of the bits read so far; it removes the already-read tail
   `0.0 b_{r-1} … b_0`;
4. `H` on the ancilla and a computational-basis measurement: outcome `b_r`.

Per earlier bit `s < r` the correction is one `P(-π / 2^{r-s})` conditioned on
`b_s`: the controlled-phase angles of the inverse QFT.  The correction is a
phase gate `P` (§2.4), never `Rz`: it matches the inverse-QFT angles, it never
sits under a `ControlledBlock`, and a unitary oracle on the round block then
compares exactly (§13, §18).

The ancilla is qubit 0 and the system register is qubits `1 … n`, as in
`QPEBlock` (ancillas first).

### Blocks (§13)

Both extend `CompositeBlockBase`.  The per-round parts they share (ancilla
`H`, the built and placed controlled unitary, the placed probe, the per-bit
correction angle) come from module-level helpers in `iqpe_block.py`; the
correction-then-`H` leaf of the round block is built inline, since the
dynamic circuit puts its conditionals between the two.  The dynamic circuit
builds its controlled unitary once and adds it `2^{m-1-r}` times per round.

- `IQPERoundBlock` — the circuit of one classical-loop round: ancilla `H`,
  state preparation, `Repeat(controlled U, power)`, `P(correction)` then `H`
  on the ancilla, and (optional) ancilla readout.  It declares `structure()`,
  like `QPEBlock`, and defines `build_vanilla()` from it in the same class
  (the unbuilt-trust rule, `_program.py`); the `Repeat`'s `ControlledBlock` is
  built inside `structure()`.  Measurement only in the last part, so
  `QarpEngine`'s structured planner lowers the controlled power as one kernel
  (§14 *Structured execution*) when the ladder pays (total count ≥ 2 and more
  gates than passes; at powers 1 and 2 it builds the one or two controlled
  applications, nothing exponential).  A unitary wider than the planner's
  power limit (12 qubits) or an engine with a device builds the ladder, as
  `QPE` does.  `correction` is a concrete float: a symbolic correction would
  make the part parametric, the planner declines it, and the ladder would be
  built, so a `Symbol` raises `TypeError`.
- `IQPEBlock` — the whole dynamic circuit: state preparation once, then per
  round `H`, the controlled `U` added `2^{m-1-r}` times, one `ConditionalBlock` per
  earlier cbit holding `P(-π/2^{r-s})`, `H`, `MeasureBlock(ancilla → cbit r)`,
  and `ResetBlock(ancilla)` between rounds (none after the last).  Children of
  a `CompositeBlockBase` get disjoint cbit ranges, so every `MeasureBlock` and
  `ConditionalBlock` carries explicit `target_cbits` onto the block's `m`-bit
  register (§8 *Uninitialised conditions*).  `n_cbits == m`.  It does **not**
  declare `structure()`: the planner refuses a trajectory command outside the
  last part on both of its paths, so a declaration buys nothing, and the
  structure guard (`tests/test_blocks/test_structure.py`) checks every
  declaring class against `unitary_matrix()`, which a circuit with `Measure`,
  `Reset` and conditions does not have.  It defines `build_vanilla()` only;
  the controlled powers are expanded, `2^m - 1` applications in all, the same
  count as `QPEBlock`.

The unitary must be phase-exact: it is placed under control, so a global phase
becomes a relative phase and shifts the estimate (§13, as for `QPE`).  The
state and unitary widths must agree; `n_bits ≥ 1`.  The blocks accept
parametric inputs, as `QPEBlock` does: a parametric `IQPEBlock` is a valid
circuit to bind later.

### Algorithm

`IQPE(CompositeAlgorithm)` in `src/qarp/algorithms/_composite/iqpe.py`, in the
style of `AmplitudeEstimation`: keyword-only options, deep copies of the input
blocks, `Self` from `build()`, a `Sampler` primitive only (`TypeError`
otherwise), `ValueError` when the sampler carries an `initial_state` (it would
seed the ancilla too).  A caller's sampler that carries `measured_qubits` or
`measured_cbits` is overwritten on the private copy in `build()`, as
`AmplitudeEstimation` does: the classical loop sets `measured_qubits=[0]` and
`measured_cbits=None`, the dynamic mode the reverse.  `build()` raises
`ValueError` when the state or unitary carries free symbols
(`free_symbols()` on `qx.Block`): `run()` takes no parameters.  `run()` before
`build()` raises `ValueError`, and `build()` clears the result attributes.

- **Classical loop.**  The circuits of rounds `1 … m-1` depend on the outcomes
  of earlier rounds, so `build()` validates and builds the state and unitary
  once, and `run()` builds and runs one `IQPERoundBlock` per round through the
  engine (`engine.build([sampler])` then `engine.run()`), as `AdaptVQE` builds
  in its loop.  Each round samples the ancilla only (`measured_qubits=[0]`).
  The probability of outcome 1 is read as `dist.get((1,), 0.0)`: an exact
  result prunes probabilities below `1e-12`, so the key can be absent.
  The bit is `1` iff the probability of outcome 1 exceeds `1/2`; an exact tie
  reads `0`.  An exact tie happens only when the phase lies halfway between
  two grid points, where both neighbours are equally good estimates, and in
  floating point it is `1/2 ± ε`, so the rule is declared, not relied on.
  `n_shots` is per round: `m · n_shots` shots in all.  `n_shots=qarp.EXACT`
  is supported and makes every bit the argmax of the exact probability.  A
  seeded engine restarts its seed ordinal at every `engine.run()`, so every
  round draws the same random tape: each round's marginal is right and the
  result reproducible, but shot noise is correlated across rounds (as in
  `QMEGS` and `AdaptVQE`; §14's decorrelation rule is about the circuits of
  one call).  No test asserts joint statistics across rounds.  Simulation
  cost: each round lowers its controlled power once.
- **Dynamic circuit.**  `build()` builds one `IQPEBlock` and compiles it with
  the sampler reading the classical register (`measured_cbits=range(m)`).
  `run()` samples once; the estimate is the modal label, ties to the smaller
  label (as `AmplitudeEstimation`).  `n_shots=qarp.EXACT` raises
  `CapabilityError` (the trajectory is non-deterministic: the existing
  `_validate_flat_commands` rejection, and the `Sampler` rule below).  On an
  engine without classical-register readout (`CudaqEngine`) it raises
  `CapabilityError` at build from the readout check in `_validate_primitive`,
  which runs before any circuit is compiled; `_reject_true_mcm` is what a
  qubit-reading `Sampler` over an `IQPEBlock` hits there.  Simulation cost: every
  shot replays the circuit after the first measurement as a trajectory, about
  `n_shots · (2^{m-1} - 1)` controlled-`U` applications beyond the first
  round.

The two modes differ on a probe that is not an eigenstate.  The dynamic mode
collapses the system register as it goes, so each shot reads one eigenphase,
with probability its overlap weight: QPE semantics.  The classical loop
re-prepares the probe every round, so each round's bit is a vote over the
overlap-weighted mixture, and a mixture can give an estimate far from every
eigenphase.  The `IQPE` docstring says the classical loop needs an eigenstate
or a dominant overlap.

### Sampler reads the classical register (§14 edit)

`Sampler` gains `measured_cbits: Optional[Sequence[int]] = None`.  When set,
the result is a `SamplingDistribution` keyed by tuples whose position `i`
holds cbit `cbits[i]`, exactly as position `i` holds qubit
`measured_qubits[i]` on the qubit path, built from the per-shot end-of-shot
register (`SamplingResult.cbit_history`).  The qubit path is unchanged when
`measured_cbits` is `None`.

- `measured_qubits` and `measured_cbits` together raise `ValueError`.  Both
  are public attributes assigned after construction (`QPE`,
  `AmplitudeEstimation` and `IQPE` do), so the check lives in `circuits()`,
  not only in `__init__`; with `measured_cbits` set, `circuits()` leaves
  `measured_qubits` `None` instead of defaulting it to every qubit.

- `_sampling_distribution.distribution_from_cbits(result, cbits)` packs the
  history into integers and reuses the `np.unique` / `bincount` tail of
  `distribution_from_result`.  It reads `result.cbit_history` once into a
  local (the binding converts the whole register on every access), normalises
  by its length, and checks that this equals `result.n_shots`.
- Exact classical-register readout is not provided (under `n_shots=EXACT` the
  engine hands an `ExactResult` with no register).  `supports_exact` stays a
  plain `bool` attribute (`PrimitiveAlgorithm` and the `Runnable` protocol
  declare it settable; a read-only property fails mypy), and
  `Sampler.measured_cbits` is a property whose setter sets
  `self.supports_exact = value is None`.  The engine's existing
  `supports_exact` check then raises `CapabilityError` at build under
  `n_shots=qarp.EXACT`.  The engine's message for that check, and its row in
  `docs/source/errors.rst`, say "no exact readout" instead of "no meaningful
  ∞-shot limit", which is not true of cbit readout of terminal measurements.
  `errors.rst` gains a row for the readout capability.
- Readout is an engine capability.  Only `QarpSimulator` fills `n_cbits` and
  `cbit_history`; the CUDA-Q simulator never does.  `Engine` gains
  `supports_cbit_readout: bool = False` (`True` on `QarpEngine`),
  `PrimitiveAlgorithm` a class-level `measured_cbits = None`, and the
  `Runnable` protocol a `measured_cbits` member; `Engine._validate_primitive`
  raises `CapabilityError` when `measured_cbits` is set on an engine without
  the capability, at build, like `initial_state`.
- A listed cbit at or beyond `result.n_cbits` raises `ValueError` naming the
  cbit: the circuit records no such register (a circuit with no recorded
  `Measure` has `n_cbits == 0`).
- Routing leaves the classical register alone: `qx.reindex_sampling_result`
  copies `cbit_history` unchanged (`router.cpp`), so a routed device needs no
  extra handling.  Pinned by a test.

Conventions edit, §14 *One result contract*: the sentence that defines the
`Sampler` result as "a read-only mapping from LSB-first bit tuples over the
measured qubits" is amended in place, not appended to, so it does not
contradict itself: "… from LSB-first bit tuples over the measured qubits, or,
with `measured_cbits`, over those bits of the end-of-shot classical register
(key position `i` is cbit `measured_cbits[i]`; `Reset` never writes a cbit;
finite shots only, on an engine with `supports_cbit_readout`), to
probabilities …".  §14's list of capability failures
gains "classical-register readout".  The `n_bits_measured` docstrings in
`_sampling_distribution.py` ("the number of measured qubits") say "measured
bits".

## API sketch

```python
# src/qarp/algorithms/_primitives/sampler.py
class Sampler(PrimitiveAlgorithm):
    def __init__(
        self,
        ket: Optional[AnyBlock] = None,
        n_shots: Optional[Union[int, Shots]] = None,
        measured_qubits: Optional[list[int]] = None,
        initial_state=None,
        measured_cbits: Optional[Sequence[int]] = None,
    ): ...

    @property
    def measured_cbits(self) -> Optional[list[int]]: ...
    @measured_cbits.setter
    def measured_cbits(self, value: Optional[Sequence[int]]) -> None:
        ...  # also sets self.supports_exact = value is None

# src/qarp/algorithms/_primitives/primitive_algorithm.py
class PrimitiveAlgorithm:
    measured_cbits: Optional[list[int]] = None

# src/qarp/engines/_runnable.py — Runnable protocol
    measured_cbits: Optional[list[int]]

# src/qarp/engines/_engine.py / _qarp_engine.py
class Engine:
    supports_cbit_readout: bool = False
class QarpEngine(Engine):
    supports_cbit_readout = True

# src/qarp/_sampling_distribution.py
def distribution_from_cbits(result, cbits: Sequence[int]) -> SamplingDistribution: ...

# src/qarp/blocks/_primitives/iqpe_block.py
class IQPERoundBlock(CompositeBlockBase):
    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        power: int,                 # controlled-U applications, >= 1
        correction: float = 0.0,    # P(correction) before the last H; a Symbol raises TypeError
        *,
        measure: bool = True,
        target_qubits: Optional[list[int]] = None,
        name: str = "IQPERound",
    ) -> None: ...

class IQPEBlock(CompositeBlockBase):
    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        n_bits: int,
        *,
        target_qubits: Optional[list[int]] = None,
        name: str = "IQPE",
    ) -> None: ...

def iqpe_correction(bits: Sequence[int]) -> float:
    """ω_r = -π · y_{<r} / 2^r for round r = len(bits), from the LSB-first
    bits already read (y_{<r} their label)."""

# src/qarp/algorithms/_composite/iqpe.py
class IQPE(CompositeAlgorithm):
    def __init__(
        self,
        state: AnyBlock,
        unitary: AnyBlock,
        n_bits: int,
        *,
        dynamic: bool = False,
        primitive: Optional[PrimitiveAlgorithm] = None,
        engine: Optional[Engine] = None,
    ) -> None: ...

    def build(self) -> Self: ...
    def run(self) -> float: ...     # the phase estimate y / 2**n_bits

    # after run(), both modes
    bits: Optional[tuple[int, ...]]        # LSB-first, length n_bits
    phase_bin: Optional[int]               # y, named as in AmplitudeEstimation
    phase: Optional[float]                 # y / 2**n_bits
    # classical loop only (None in the dynamic mode)
    round_distributions: Optional[tuple[SamplingDistribution, ...]]  # round order
    round_probabilities: Optional[tuple[float, ...]]                 # P(outcome 1) per round
    # dynamic mode only (None in the classical loop)
    distribution: Optional[SamplingDistribution]   # over n_bits-tuples, LSB-first
    result_probability: Optional[float]            # of the modal label
```

Exports: `qarp.blocks.IQPEBlock`, `qarp.blocks.IQPERoundBlock`,
`qarp.algorithms.IQPE`, each at its sorted place in `__all__`
(`test_conventions_exports`).  `iqpe_correction` lives in the private block
module, unexported, and the algorithm imports it from there (the
`validate_amplification_blocks` precedent).

## Test plan

`φ` values are kept off the fixed point `φ ↔ 1 - φ` (the trap `test_qpe`
documents), off `φ = 0`, and off exact halfway ties unless the test is about
ties.  Every tolerance on a phase is a circular distance,
`min(|d|, 1 - |d|)` with `d = (φ̂ - φ) mod 1`.  A statistical comparison of a
sampled distribution `p̂` over `M` outcomes from `N` shots with an analytic `p`
uses the total variation distance `TVD = ½ Σ_y |p̂_y - p_y|` against
`½ √((M-1)/N) + √(ln(10⁶) / (2N))`: the first term bounds `E[TVD]` (Cauchy–
Schwarz), the second is McDiarmid's bound (one shot moves the TVD by at most
`1/N`), so a correct implementation fails with probability below `10⁻⁶` for
any `p`.

| Test | Oracle | Location |
|---|---|---|
| `distribution_from_cbits` on a synthetic result (an object with `cbit_history`, `n_cbits`, `n_shots`): packing, key order, normalisation, the `len(history) == n_shots` check | hand-written register | `tests/test_sampling_distribution.py` |
| H, measure → c0, conditional X: cbit distribution `{0: ½, 1: ½}` within the TVD bound, and the X fires exactly when c0 = 1 | analytic Born probabilities | `tests/test_algorithms/test_primitives/test_sampler_cbits.py` |
| `Sampler(measured_cbits=[0, 1])` on X; measure → c0; X; measure → c1: every shot `(1, 0)` | analytic (deterministic outcomes) | same |
| measure → c0, reset, measure → c1 after X: c0 = 1, c1 = 0 every shot; qubit counts alone would say 0 | analytic | same |
| key order: three cbits with known values give the LSB-first tuple | §1 bit order, hand-written value | same |
| routed device (`QarpEngine(device=…)`, three or more system qubits on a line so routing inserts SWAPs; asserts the compiled layout is not `None` and the SWAP count is positive, so the test cannot pass vacuously): cbit distribution unchanged | the unrouted analytic distribution | same |
| terminal measurements only (program path) and a `QPEBlock` lowered unbuilt (`controlled_powers` kernel): the register holds the measured bits | analytic (dyadic phase, deterministic) | same |
| both fields assigned after construction → `ValueError` at build; with `measured_cbits` set `measured_qubits` stays `None` after build | contract | same |
| `batch_run` over a parametric `Ry(θ)`, measure → c0, `θ` away from 0 and π: `P(1) = sin²(θ/2)` per point within the TVD bound | analytic | same |
| `cbits` not sorted (`measured_cbits=[2, 0]`): key position `i` holds `cbits[i]` | hand-written value | same |
| `measured_qubits` and `measured_cbits` both set → `ValueError`; `n_shots=EXACT` → `CapabilityError` at build; cbit beyond `n_cbits` → `ValueError` | contract | same |
| `Sampler(measured_cbits=…)` on an engine with `supports_cbit_readout = False` (a stub engine; `CudaqEngine` when built) → `CapabilityError` at build | contract (§14) | `tests/test_engines/test_capability_validation.py` |
| `iqpe_correction` equals the per-bit sum `Σ_s b_s · (-π/2^{r-s})` for every bit string up to `m = 5` | inverse-QFT controlled-phase angles (Nielsen & Chuang §5.1), hand-tabulated for `m = 4` | `tests/test_blocks/test_primitives/test_iqpe_block.py` |
| `IQPERoundBlock` (no readout) unitary equals `(I_sys ⊗ H)(I_sys ⊗ P(ω))·C-U^p·(I_sys ⊗ H)·(S ⊗ I_anc)`, `S` the state preparation, composed with `np.kron` with qubit 0 (the ancilla) innermost (§1); `atol=1e-12`, no global phase taken out | numpy matrix product of `U` and `S` | same |
| `IQPEBlock` structure: `n_cbits == m`, round `r` measures into cbit `r`, `m-1` resets, `m(m-1)/2` conditionals with the tabulated angles | hand count / table | same |
| `IQPEBlock` with `n_bits = 1`: no reset, no conditional; the label is the one measured cbit | analytic | same |
| `IQPERoundBlock` in the `DECLARING` registry (`measure=False`, power ≥ 4, a non-permutation `U` with non-zero eigenphases, a non-zero correction such as `0.37`, so the guard checks where `P` sits and its sign): its structure matches `unitary_matrix()` and the planner lowers a `controlled_powers` kernel | existing structure guard (unitary oracle) | `tests/test_blocks/test_structure.py` |
| `IQPERoundBlock(correction=Symbol)` → `TypeError` | contract | `tests/test_blocks/test_primitives/test_iqpe_block.py` |
| `IQPEBlock` under a qubit-reading `Sampler` on `CudaqEngine` → `CapabilityError` from `_reject_true_mcm` (skipped when CUDA-Q is not built) | contract (§8) | same |
| classical loop, `U = P(2πφ)` on `|1⟩`, dyadic `φ ∈ {3/16, 5/16, 11/16, 13/16}`, `m = 4`, EXACT and 200 shots: `phase == φ`, bits match the binary expansion | analytic `φ` | `tests/test_algorithms/test_composite/test_iqpe.py` |
| dynamic, same `U` and `φ`, 200 shots: every shot gives the label `φ·2^m` (`m = 4`, so conditionals on up to three earlier cbits fire) | analytic `φ` | same |
| classical loop, non-dyadic `φ` (e.g. 0.3, 0.71), EXACT: the label is `round(φ·2^m) mod 2^m`, the circularly nearest grid point; `round_probabilities[r] == sin²(π 2^{m-1-r} φ + ω_r/2)` to 1e-12, with `ω_r` computed from the bits of that oracle label, never from `iqpe.bits` | analytic nearest grid point and per-round probability (closed form, independent of the circuit) | same |
| classical loop, `φ = 0.3`, `m = 4`, 200 seeded shots: label `round(0.3·16) = 5` (round margins `|p₁ - ½| ≥ 0.40`) | analytic nearest grid point | same |
| wraparound, `φ = 0.99`, `m = 4`, both modes: estimate `0.0`, never `1.0` | analytic (`round(φ·2^m) mod 2^m = 0`) | same |
| dynamic, non-dyadic `φ`, 4000 shots: label distribution matches the Fejér kernel `|Σ_{x<M} e^{2πix(φ - y/M)}|² / M²` within the TVD bound (0.072 at `m = 4`) | analytic textbook-QPE distribution | same |
| dynamic, two-eigenphase probe: on one qubit `U = GPhase(2πφ_a)·P(2π(φ_b - φ_a))`, probe `Ry(2 acos √0.7)|0⟩`, `φ_a = 0.3` (weight 0.7), `φ_b = 0.71` (weight 0.3), `m = 4`: distribution matches the 0.7/0.3 mixture of the two Fejér kernels within the TVD bound.  `GPhase` under control also exercises phase exactness | analytic | same |
| classical loop, the same probe, EXACT: per-round probabilities equal `Σ_j w_j sin²(π 2^{m-1-r} φ_j + ω_r/2)`, with the bits from a standalone numpy greedy loop over that closed form | analytic | same |
| H₂ (JW, `scaled_h2_hamiltonian_jw`) shifted by `0.3·I` so the ground eigenphase is `0.3`, not the fixed point 0; `TrotterBlock(-H, 4, steps=5, time=2π)` from HF, `m = 6`, both modes: circular distance to `0.3` at most `2^{-6}` (the Trotter shift is `7.7·10⁻⁴`) | exact diagonalization of the shifted fixture Hamiltonian | same |
| exact tie (`φ = 1/32`, `m = 4`, EXACT): the estimate is `0` or `1/16` | analytic; both neighbours accepted | same |
| `IQPE(dynamic=True)` on `CudaqEngine` → `CapabilityError` from the readout check (skipped when CUDA-Q is not built) | contract (§14) | same |
| dynamic + `n_shots=EXACT` → `CapabilityError`; non-`Sampler` primitive → `TypeError`; `initial_state` set → `ValueError`; width mismatch, `n_bits < 1`, free symbols → `ValueError`; `run()` before `build()` → `ValueError` | contract | same |
| a caller's sampler with `measured_qubits` / `measured_cbits` set is overwritten per mode; the caller's object is untouched | contract | same |
| the two modes agree on dyadic `φ` (additional, not the oracle) | round trip | same |

Every test constructs its blocks inside the test (no module-scope `qarpx`
objects), with seeded engines.

## Phases

### Phase 1 — Sampler reads the classical register

- [x] `distribution_from_cbits`, `Sampler.measured_cbits` property and
  validation in `circuits()` *(2026-12-11)*
- [x] `supports_cbit_readout` on `Engine`/`QarpEngine`, `measured_cbits` on
  `PrimitiveAlgorithm` and `Runnable`, the check in `_validate_primitive` *(2026-12-11)*
- [x] §14 conventions edit; `n_bits_measured` docstrings; Sampler paragraph
  in `docs/source/algorithms.rst`; `supports_exact` message and the readout
  row in `docs/source/errors.rst` *(2026-12-11)*
- [x] `test_sampler_cbits.py`, `test_sampling_distribution.py`,
  `test_capability_validation.py` *(2026-12-11)*

### Phase 2 — Classical-loop IQPE

- [x] `iqpe_correction`, the shared round-part helpers, `IQPERoundBlock`,
  exports; `EXCLUDED` entry in `tests/strategies.py`, `DECLARING` entry in
  `tests/test_blocks/test_structure.py` *(2026-12-11)*
- [x] `IQPE` with `dynamic=False`, exports *(2026-12-11)*
- [x] block and algorithm tests for the classical loop *(2026-12-11)*

### Phase 3 — Dynamic-circuit IQPE

- [x] `IQPEBlock`, exports; `EXCLUDED` entry in `tests/strategies.py` *(2026-12-11)*
- [x] `IQPE(dynamic=True)` *(2026-12-11)*
- [x] block and algorithm tests for the dynamic mode, cross-mode agreement *(2026-12-11)*

### Phase 4 — Documentation and example

- [x] IQPE section in `docs/source/algorithms.rst` after DOS-QPE (both
  modes, the non-eigenstate difference, shot accounting, simulation cost);
  blocks in `docs/source/blocks.rst`; `IQPE` row in the phase-estimation table
  of `docs/source/tutorial.rst`.  rst code blocks are linted against the live
  API *(2026-12-11)*
- [x] `examples/algorithms/composite/mwe_iqpe.ipynb`: synthetic phase and an
  H₂ Trotter run in both modes, compared with `QPE`; H₂ built live with pyscf,
  never from `tests/assets`; small `m` and dynamic-mode shots (nightly
  `nbmake`); notebook JSON `indent=1` like its siblings *(2026-12-11)*
- [x] `CHANGELOG.md` *Unreleased* entry: `IQPE`, `IQPERoundBlock`,
  `IQPEBlock`, and `Sampler(measured_cbits=…)` *(2026-12-11)*

## Decisions

Settled with the user before the plan was written:

- One `IQPE` algorithm with a `dynamic` option; both modes land in this PR.
- The dynamic mode reuses one ancilla (measure, reset, conditional
  corrections), so `Sampler` gains classical-register readout in this PR.
- Tier Structural, for the §14 edit.

Settled in review (numerics and architecture peer reviews of this plan):

- Two public blocks, `IQPERoundBlock` and `IQPEBlock`, not one block with a
  mode argument: they are different circuit families (a unitary round with one
  cbit; a non-unitary circuit with `m` cbits), and each is what a user emits
  or costs for its mode, as `QPEBlock` and `AmplitudeEstimationBlock` are.
- `IQPERoundBlock` declares `structure()`; `IQPEBlock` does not (see Blocks).
- Classical-register readout is an engine capability, declared and enforced
  at build like `initial_state` (see Sampler).
- The input blocks are named `state` and `unitary` in both blocks and the
  algorithm.  `n_bits`, not `n_ancilla`: there is one ancilla.

## Deviations log

- Phase 1: the §14 sentence quoted in Design also says "on an engine with
  `supports_cbit_readout`", the capability the same section introduces.
- Phase 1: the `measured_cbits` setter writes `supports_exact` as
  `value is None and type(self).supports_exact`, so a subclass declaring
  `supports_exact = False` keeps it; for `Sampler` itself this is the
  planned `value is None`.
- Phase 1: `distribution_from_cbits` also raises `ValueError` on a register
  with no shots, a case the plan did not list.
- Phase 1: the "terminal measurements only (program path)" test row reads
  terminal-only circuits through `QarpEngine`, but no assertion pins that
  they ran the program path: `Engine.kernels` lists `gates` for both paths.
- Phase 1: `Sampler.measured_cbits = []` raises `ValueError`.  The plan left
  the empty list open; read as cbits it would give a 0-bit distribution while
  `measured_qubits=[]` reads every qubit, so the two readouts would disagree
  silently.
- Phase 1: `Sampler`'s `measured_cbits` takes `Optional[Sequence[int]]` in
  `__init__` and the setter, and is read back as `Optional[list[int]]` (the
  setter copies, so a caller's list is never aliased); the API sketch had
  `list` for both, which made `Sampler(measured_cbits=range(m))` fail mypy.
- Phase 2: the shared round parts come from several helpers
  (`_ancilla_h`, `_controlled_unitary`, `_placed_state`, `_bit_correction`),
  not one; the round block's correction-then-`H` leaf is built inline, since
  the dynamic circuit puts its conditionals between the two.
- Phase 2: `IQPERoundBlock` omits `P` when the correction is exactly zero
  (`P(0)` is the identity, so the unitary is unchanged; the gate count drops
  by one), and rejects `correction=True` with `TypeError` as `power`
  rejects a bool.
- Phase 2: validation and the vote are module-level helpers not in the API
  sketch: `validate_iqpe_blocks` and `validate_n_bits` in the private block
  module (the `validate_amplification_blocks` precedent) and `_majority` in
  the algorithm module.  None is exported.
- Phase 3: `IQPEBlock` adds its one built controlled unitary `2^{m-1-r}`
  times per round instead of a `Repeat`: it declares no `structure()`, so no
  reader of a `Repeat` exists for it.
- Phase 3: `IQPE.dynamic` is a read-only property fixed at construction, so
  the mode `run()` uses is the one `build()` compiled.
- Phase 4: the notebook adds a third section beyond the plan's two, a mixed
  probe on which the classical loop lands 0.09 from the nearer eigenphase
  while the dynamic circuit reads both, illustrating the documented
  difference between the modes.
- Phase 4: the notebook sweeps the loop over H₂ from 4 to 20 bits, down to the
  Trotter error, instead of one small `m`; plots that sweep and the mixed
  probe; and closes with a table comparing the two modes and `QPE`.
- Phase 4: `docs/source/configuration.rst` (outside the green-lit Scope, now
  added to it) and §13 of
  `qarp_conventions.md` name `IQPE`'s round block next to `QPE` and `DOSQPE`
  as a block that declares its controlled power, so their lists stay
  complete.
- Review: the controlled-powers kernel built `U^(2^b)` by squaring, which
  doubled the departure from unitarity each step (probabilities summing to
  1.02 at 2^50); IQPE's single ancilla made such powers cheap to ask for.
  A Newton-Schulz polar step, `X(3I - X^H X)/2`, now runs on every eighth
  square.
- Review: the planner snapped a span within `1e-10` of a permutation to it
  even when repeated, so a near-identity `U` raised to a large power lost its
  phase.  `permutation_table` takes a `tolerance` (binding and stub updated,
  ABI bump), the planner asks for `1e-10 / count` for a repeated span or a
  ladder's `U`; a repeat lowered to one table never goes below its span's
  rounding, one machine epsilon per gate and at least 16, nor above `1e-10`
  (so permutations built from rounded gates, `H·Z·H` or 25 Clifford+T
  Toffolis 1e-14 off, keep their fast path), the ladder refusal has no floor
  (its alternative, `ControlledPowers`, is exact for a tiny angle), and §14
  states the rule and its bound.  A
  repeat walked copy by copy still snaps each copy at `1e-10`.  The polar
  step runs every 8 squarings, which keeps the departure from unitarity
  below 2^8 rounding units at a quarter of the extra cost.
- Review: `n_bits` is capped at 20 in the dynamic mode (the circuit holds
  `2^m - 1` controlled applications) and at 52 in the loop (float64 phase
  precision); `IQPERoundBlock.power` at `2^64 - 1` (the kernel's exponent).
- Review: a dynamic `run()` raises when another algorithm has built on the
  engine since `build()`; `n_shots < 1` raises at `build()` and an empty
  round raises in `run()`.
- Review: `Sampler.measured_cbits` validates on assignment (ordered,
  non-negative integer indices, no bools), `Sampler.run()` repeats the
  exclusivity check and its message says to clear `measured_qubits`, and the
  engine reads `measured_cbits` with `getattr` so a duck-typed `Runnable`
  without it still builds.
- Review: the docs state the odd-`n_shots` advice, how one wrong early vote
  propagates, the loop rebuilding the engine every round, and both caps.
- Review: the IQPE docs say that many bits need a `U` on at most 12 qubits:
  a wider one walks its power copy by copy, or snaps to a permutation within
  its rounding, so a phase within that rounding reads as 0.
- Merge with the extension contract: `supports_cbit_readout` joins the §20
  capabilities (hook table, capability list, `Engine` docstring, the
  *Extensions* page and the pinned defaults), `check_engine` reads two cbits
  back on an engine that declares it, and the rejection message names the
  attribute as the `initial_state` one does.
- Merge with `OqtopusEngine` (#60): both branches had set the ABI to 19, so
  it is 20.
- Second review: the planner read a matrix entry of `1e-14` or less as "does
  not couple", whatever the tolerance, so `Rx(θ)` below `2e-14` rad was left
  out of every power and a phase of `2^-52` read 0.  The cutoff is now the
  smaller of `1e-14` and the tolerance divided by the span's gate count
  (`program.cpp`; no binding changes, so no ABI bump).
- Second review: a repeat refused as one table was built and walked copy by
  copy, and each copy was then snapped at `1e-10`, so the refusal cost time
  and bought no accuracy.  The copies are now walked under the repeat's own
  bound: the first copy is planned once and its kernels stand for every
  copy.  The rounding floor counts a gate's angle above 1 rad, so a Draper
  adder with unreduced angles keeps its table; one span's table is derived
  once for all the counts it serves (a classical span never reads the
  tolerance); a count beyond float range plans.  §14 states the rule as it
  now is, names what it costs a QPE ladder over rounded gates, and says
  where no count is read: equal children wired one by one, and a declared
  repeat under a dagger, are still planned child by child at `1e-10`.
- Second review: the unitarity bound of the controlled-powers kernel is
  relative, of the order of 2^8 times the departure of `U` itself, not 2^8
  machine epsilons (§14, `CHANGELOG.md`, the kernel's comment).  The polar step forms
  `3I - X^H X` in place, so a kernel that never takes it allocates no
  identity.
- Second review: `Sampler` wrote `supports_exact` on every construction,
  which raised for a subclass declaring it as a property and overwrote one
  set before `super().__init__()`.  `Sampler.supports_exact` is now a
  property, the assigned value and no cbit readout, and the `measured_cbits`
  setter writes nothing: a value assigned at any time, or declared by a
  subclass as an attribute or a property, stands.
- Second review: `IQPE.n_bits` is read-only, like `dynamic`; `build()` and
  `run()` clear the previous result first, so one that raises leaves none;
  `IQPERoundBlock` refuses a non-finite `correction`.
- Second review: a dynamic `run()` compares the engine's built primitives
  with its own sampler before running, not the results after: the other
  algorithm's circuits are not executed, and one with free symbols no longer
  raises its own error first.
- Second review: `Sampler.measured_cbits` refuses a mapping as it refuses a
  set; a dict was read as its keys.
- Second review: the polar step made `Program.add_controlled_powers` right
  for a unitary only, while its docstring promised `matrix**exponent`:
  `diag(1, 1.001)` at 2^10 gave 0.547 for 2.783.  The docstring now states
  that the matrix must be unitary, and the stub is regenerated; a check
  would cost one `2^n × 2^n` product per kernel, and the planner passes
  unitaries only.  The signature is unchanged, so no ABI bump.
  as `run`, which reach the results through different hooks.
- Second review, statements corrected: the classical loop is cheap up to
  about 8 qubits and possible up to 12 (each round's kernel squares a
  `2^n × 2^n` matrix once per bit of its power); a seeded engine changes the failure rate of a run with
  few shots, in either direction; the rounding of a long `U` can cost the
  last bits; `IQPERoundBlock` can run as one kernel, not "when that is
  cheaper"; a ladder whose kernel would not pay runs copy by copy (§14);
  `docs/source/engines.rst` lists the cbit readout among what
  `OqtopusEngine` refuses at build (outside the Scope, now added to it);
  the dynamic limit is about 3 GB, not over; `docs/contributions/to_do.md`
  names the ABI counter as 20; `CHANGELOG.md` names the new `Runnable`
  member.
