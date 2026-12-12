# Review of #45 plan — Add `LUCJBlock`, the local unitary cluster Jastrow ansatz

Gate 1 review of `lucj_block_plan.md` at `75d3e09` (plan blob `1bd8370`), checked against
the code at `develop` `8e110af` and against ffsim 0.0.86 read from source. No implementation
exists yet, so this checks the plan's claims against the code, and its design against what it
will meet. Findings only; the green-light is the reviewer's call. `plan:N` is a line of the
plan at `75d3e09`.

## Summary

The circuit is right. A dense model of the planned construction matches both ffsim's
`UCJOpSpinBalanced` and a first-principles ladder-operator product to 1e-14 for norb 2–4,
L = 1, 2, with and without the final rotation, over all-to-all, square, hex, heavy-hex and
custom pairs. The Jastrow angles and counts (including the factor ½ and the full-angle
opposite-spin diagonal), the merge `R_0 = U_1†, R_k = U_{k+1}†U_k, R_L = F·U_L`, the
FSWAP network (depth N−1, N(N−1)/2 gates) and the interaction-pair patterns all agree with
ffsim. What needs work before a green-light:

- **B1.** Scope misses `vqe.py` and `qaoa.py`; the plan's own usage example raises `TypeError`.
- **B2.** The `VQA` hook changes §17, and the plan does not name a conventions edit.
- **B3.** The reference sign is per determinant, not global; a test written as worded fails.
- **B4.** The brickwork as worded is not universal, so `parameter_map_from_matrix` could not
  fit a general `u`.

B3 and B4 are wording errors in a design the author's prototype evidently got right; one
sentence fixes each. B1, B2, S1, S2 and S5 exist only because of the `VQA` hook, so they fall
away if Q1 is answered "no hook"; settle Q1 first.

Should fix: S1–S10. Nits: N1–N10. Five questions for the humans close the review.

## Blockers

### B1. Scope misses `vqe.py` and `qaoa.py`

plan:104 says the hook "applies to `VQE`/`QAOA` (inherited `run`)", and plan:163-164 calls
`VQE(..., parameter_transform=...)`. `VQE.__init__` lists its keywords explicitly
(`vqe.py:15-26`) and forwards them by name (`vqe.py:53-64`); `QAOA.__init__` does the same
(`qaoa.py:19-31`, `:81-92`). Neither accepts `parameter_transform` without an edit, so the
example raises `TypeError`. Add both files to Scope, and test rows for both constructors.

Only `VQE` and `QAOA` subclass `VQA` directly; `ProjectedVQE` does through `VQE` (S2). SSVQE,
VQD, PCE, VFF, AdaptVQE and AdaptVQD derive from `CompositeAlgorithm` and keep their own
`run()`, so they will not get the hook. Say so.

### B2. The hook changes §17; name the conventions edit

§17 says "Every positional parameter vector in the public API (`initial_parameters`,
optimizer `res.x`) aligns to this order" (`qarp_conventions.md:959-960`) and that the
variational algorithms "accept a `{symbol: value}` mapping for `initial_parameters`"
(`:992-994`). With a transform, `initial_parameters` and `result.x` live in y-space, and a
mapping cannot apply. Binding stays by name, since the transform returns a mapping, so §17's
purpose survives; but §17 handles its one existing non-canonical surface by writing it in
(VFF, `:997`), and this one needs the same sentence.

The plan does not name the edit: Scope has no `qarp_conventions.md`, and the PR body ticks
"Conventions checked". (plan:55's "no conventions edit" is about the register layout only, and
is right there.) The template asks the Design to "flag explicitly if any convention needs a
deliberate edit" (`_template.md:31-33`). Add `docs/contracts/qarp_conventions.md` to Scope and
say what §17 will read. It is a one-sentence fix; blocker because a structural plan's
convention edits are what Gate 1 green-lights.

### B3. The reference sign is per determinant, not global

plan:107-109 states the formula `(−1)^{#(p<q): β_p, α_q occupied}` and calls it "a global
sign". The formula is right for each determinant `D`, and that is the point: ffsim's
α-then-β string ordering and qarp's abab ordering differ by `s(D)` on every amplitude. The
comparison is `ψ_qarp[idx(D)] = s(D0) · s(D) · ψ_ffsim[D]`, with `D0` the reference. With
both factors the state matches ffsim to 5e-15 in fourteen cases across two independent
models (N = 2–5, open and closed shell, L = 1, 2, with and without F); with the global sign
alone the largest amplitude error is 0.2–1.3. qarp's Jordan-Wigner puts an ONV basis state
at `+a†_0^{n_0} a†_1^{n_1} … |vac⟩`, ascending in abab; ffsim's is the same ascending product
in α-then-β order, which is where `s(D)` comes from. An energy comparison cannot see the
difference, so only the state rows catch it.

State the basis map (ffsim's string address → qarp LSB abab index) and the per-determinant
sign in the Design. Keep the conversion in the test, not in `generate.py`, and pin it on the
HF state and one single excitation, so a converter bug cannot hide behind a matching sign
error.

### B4. The brickwork as worded is not universal

plan:71-73: "N layers of nearest-neighbour Givens, each `G(θ)` followed by `P(φ)`, then a
phase layer; N² parameters". Read in circuit order, the last `P` on each mode merges with
the final phase layer, so the map from the N² parameters to U(N) has rank N² − (N − 1): 3 of
4 at N = 2, then 7, 13, 21, 31 up to N = 6. A random unitary does not fit: the best
least-squares fit over 20 starts leaves a Frobenius residual of 0.91 at N = 3 and 0.55 at
N = 4. Placing `P(φ)` before each `G(θ)`, or the phase layer first, gives full rank N² at
every N checked, with `P` on either mode of the pair, and fits the same targets to 1e-15.
Pin the time order and which mode carries `P`.

It is also not ffsim's gate. ffsim emits `XXPlusYY(2θ, φ − π/2)` per pair
(`qiskit/gates/givens_ansatz.py`): full-angle θ, a two-sided phase, and the opposite rotation
sense to qarp's `GivensBlock` (`[[c, −s], [s, c]]` at half angle). So qarp's circuit symbols
are not ffsim's angle parameters; only the K vector is shared. Say so, since
"ffsim's brickwork Givens layout (`GivensAnsatzOp`)" invites the reader to bind ffsim angles
directly.

## Should fix

### S1. `VQA` y-space semantics are unspecified, and one case fails silently

Every place that turns `result.x` into symbols assumes circuit-symbol space:

- `optimal_parameters` returns `self.ket.parameter_map(self.result.x)` (`vqa.py:109`), and
  `final_block` does the same (`vqa.py:201`); `initial_parameters` goes through
  `resolve_initial_parameters` (`vqa.py:93`), which checks length against `ket.symbols`
  (`_params.py:36-42`). With the final rotation the lengths coincide: K has
  L(N² + n_aa + n_ab) + N² entries (`ucj_spin_balanced.py:203-206`) and the circuit has
  (L + 1)N² + L(n_aa + n_ab) symbols. So when the ket holds only the LUCJ block, an
  unbranched path passes the length check and silently binds K values as gate angles.
  Without F the lengths differ by N² and it fails loudly. The plan's own example passes t1,
  which is the with-F case; the S1 test rows must use it.
- `resolve_initial_parameters` also accepts a mapping (`_params.py:19`); with a transform it
  must reject one.
- `run()` returns `(self.result.fun, self.result.x)` (`vqa.py:203`). Say whether that is y*
  or the angle vector.
- QAOA nudges an all-zero start by `GRAD_MIN_THRES` (`qaoa.py:94-96`); with a transform that
  acts on y.
- Validate once, at construction, that the transform's keys equal `set(ket.symbols)`.
  `parameter_map_from_ucj` covers only its own block, so a ket with any other parametric
  block otherwise fails deep in the engine.
- `optimal_transform_parameters` is sketched as a plain attribute (plan:154). The house
  pattern is a property that raises before `run()` (`vqa.py:104-109`).

Add a test row for each.

### S2. The `ProjectedVQE` rejection cannot fire as written

`ProjectedVQE.__init__` has its own explicit signature (`projected_vqe.py:272-284`) and calls
`VQE` with a fixed keyword set and `gradient=False` (`:292-302`). It never receives a
transform, so a user passing one gets Python's `TypeError`, and the plan's row (plan:196)
passes on that alone. The real hazard is `ProjectedVQE.run()`, which zips `ket.symbols`
against the returned parameters (`:375`), and that only breaks if a transform reaches it.
Either leave the keyword off `ProjectedVQE` and drop the row and the file from Scope, or add
the keyword only to raise, and say which.

### S3. `OrbitalRotationBlock`: dispatch, `dagger`, `real=True`, a stale message

- **Dispatch.** `givens_angles` treats a complex-dtype `u` with `|imag| ≤ 1e-10` as real
  (`orbital_rotation_block.py:26`, `:42-45`). "A real `u` emits today's circuit unchanged"
  (plan:69) needs the same rule stated, a tolerance on the imaginary part, not
  `np.iscomplexobj`. `SlaterDeterminantBlock` always passes a float matrix
  (`slater_determinant_block.py:124-125`, `:145`, `:169`). `BasisRotationAveraging`
  (`basis_rotation_averaging.py:131`) passes `eigh` output of the integrals
  (`_basis_rotation_grouping.py:115`, `:123`, `:168`), and `_validate_restricted_integrals`
  checks symmetry, not dtype (`:51-81`): complex-dtype integrals with zero imaginary part give
  complex-dtype rotations. Under an `iscomplexobj` rule that caller would silently switch to
  the brickwork circuit, so the tolerance rule is necessary, not just tidy.
- **`dagger`.** Behaviour of `dagger=True` for complex and parametric `u` is unstated and
  untested; `BasisRotationAveraging` is the existing `dagger` user. Add a row: the complex and
  parametric dagger equals `thouless_unitary(u)†` exactly.
- **`real=True`.** A fixed-position real brickwork with only θ symbols spans SO(N); it cannot
  reach `det u = −1`, which today's path handles with the Z layer. Say whether `real=True`
  raises on `det u = −1` or keeps a fixed phase layer.
- **Stale message.** `slater_determinant_block.py` says `GivensBlock`/`OrbitalRotationBlock`
  have "no complex phase parameter" in its docstring (`:106-110`) and "no complex phase gate"
  in a raised error (`:120-123`). For `OrbitalRotationBlock` that becomes false. Add the file
  to Scope for a wording change; complex `SlaterDeterminantBlock` stays an open item.

### S4. The `from_t_amplitudes` K-vector oracle depends on the eigensolver's choices

plan:186 asserts "K vector equals ffsim's for H2O and N2". The double factorization is not
unique. ffsim takes the factors from `np.linalg.eigh` on complex Hermitian matrices
(`linalg/double_factorized_decomposition.py:601`), so each eigenvector carries a free U(1)
phase, and phases and degenerate-subspace bases differ between LAPACK builds. Flipping one
eigenvector of `U_0` leaves the state exactly unchanged and moves K by O(1) (2.4 and 4.0 in
two instances; H2O, `n_reps` = 2). A live pyscf t2 adds MO sign flips
(`tests/assets/molecules/generate.py:10` warns about them).

N2 (all-electron STO-3G, RHF, 1.1 Å) is worse. Its outer eigenvalues are 0.239738, then
0.052245, 0.052041 and 0.034161 each twice, and ffsim emits two terms per outer eigenvalue
(same file, `:602-608`), so `n_reps` of 3–5, 7–9 or 11–13 cuts a degenerate pair. Since the UCJ
operator is an ordered product, even a whole pair leaves the state dependent on the basis
chosen inside it. Perturbing t2 by 1e-9, which re-picks that basis, changes the all-to-all
state by 1e-9 at `n_reps` 1 and 2, but by 1.2e-2, 2.4e-2 and 1.2e-2 at 3, 4 and 5, 8.8e-5 at
6, 7.2e-3 at 7 and 1.6e-4 at 10. Its inner spectrum is degenerate too: the leading term's
eigenvalues are −0.478 twice, +0.478 twice, ±0.208 and 0 four times. Mixing two eigenvectors
inside the −0.478 pair leaves the all-to-all state unchanged (2e-15) but moves the
square-masked state by 2e-2. A rotation inside the null space changes neither, since J's rows
and columns vanish there, so H2O's inner null space (three-fold all-electron at 0.96 Å,
104.5°; two-fold with a frozen 1s) affects K equality only. H2O has no outer degeneracy.

Store t1 and t2 in the fixture and feed those. Compare quantities that do not depend on the
eigenvector choice: the state or energy at that K, or the reconstructed t2. For N2 only
`n_reps` ≤ 2 gives a reproducible state; avoid N2 with masked pairs. Exact K equality can
stay as an extra check where the spectrum is non-degenerate. Name geometry, basis and frozen
core for every fixture molecule; the degeneracies above change with them.

### S5. The converged-energy row compares two optimiser endpoints

plan:195 asserts the hook's L-BFGS-B result within 1e-6 Eh of ffsim's. Both are local
optimisations of a non-convex surface with different gradient noise, so agreement to 1e-6 is
not guaranteed; the plan's own measurement (plan:42-43), that gate-angle and K coordinates
end 8–22 mEh apart, shows the endpoint depends on the path. `n_reps` is unstated. H2O/STO-3G
is 14 qubits, and the optimiser's finite differences over 100+ K parameters make it slow. The
H2 → FCI row (plan:189) is the real oracle here. Assert bounds instead
(`E_FCI ≤ E_opt < E(K0)`) and mark the row `slow`.

### S6. The live ffsim row never runs in CI

On `develop`, ffsim is only in the `[bench]` extra (`pyproject.toml:147`), and `[full-dev]`
does not include it. The one job that installs `[bench]` runs only
`python -m benchmarks.smoke` (`nightly.yml:104-106`); the `[integrations]` job runs only
`tests/test_emit` and `tests/test_absorb` (`nightly.yml:76-79`); `ci.yml` installs
`[full-dev]` only. So the `importorskip` row (plan:185) runs nowhere, and it is the only
detector of ffsim drift against the stamped fixtures. Name where it runs (a CI change, which
is the maintainers' call) or mark it local-only. Name the install route for `generate.py`
too, e.g. `pip install -e ".[bench]"`.

### S7. `OrbitalRotationBlock` belongs in `FACTORIES` once it has a parametric mode

`tests/strategies.py:222` lists it in `EXCLUDED` with the reason "Givens angles are classical
data from the orthogonal matrix; no free symbols". The parametric mode makes the reason false
and leaves the mode outside the symbols contract. Move it to `FACTORIES` (`:170`). Nothing
forces the move: the completeness guard skips any name in `EXCLUDED`
(`test_symbols_contract.py:62`), so a stale entry is never flagged, whatever the comment at
`strategies.py:209-210` says. It is reviewer-enforced. Entries in `FACTORIES` also feed the
pipeline sweep across engines and devices (`PIPELINE_BLOCKS`, `:363`), so keep both new
factories small (norb = 2).

### S8. Renames must reach `parameter_map_from_ucj`

`UCCBlock` overrides `replace_symbols` to keep its private pairing list in step
(`ucc_block.py:118-123`). `LUCJBlock` and the parametric `OrbitalRotationBlock` keep a
role → symbol pairing too, so after a rename the map must return the renamed symbols. The
`FACTORIES` row checks `.symbols` only. Add a row: the keys of `parameter_map_from_ucj` equal
`set(block.symbols)` after `replace_symbols`, and for two blocks with different
`symbol_postfix` in one ket.

### S9. Missing test cases

- §13 requires structured targets alongside random ones (`qarp_conventions.md:550`). The rule
  is written for unitary synthesis, and the brickwork decomposition has the same kind of
  branches: test identity, diagonal phases, a permutation, a real orthogonal matrix in
  parametric mode. Identity is on the default path: ffsim pads missing reps with identity
  rotations (`ucj_spin_balanced.py:511-519`), so `R_k = I`.
- The first-principles oracle (plan:180) must be the unmerged product
  `F · Π U_k e^{iJ_k} U_k†`, built from ladder matrices directly in abab, so it shares neither
  the merge nor the FSWAP network with the implementation. Say so.
- Open shell (the prototype covered it, plan:39-40; the table does not), odd norb and
  norb = 1, a `target_qubits` offset inside a larger register, `dagger()`.
- t1 → F. ffsim sets `generator[:nocc, nocc:] = −t1*` and `generator[nocc:, :nocc] = t1ᵀ`
  (`variational/util.py:109-110`).
- `n_reps` larger than the factorization, `max_ab_orbital`, a wrong-length K and an
  incomplete transform raising.

### S10. `ucj_transform` and `initial_ucj_parameters`

- `ucj_transform = parameter_map_from_ucj` (plan:143) gives one method two public names and
  binds the base function, so a subclass override of `parameter_map_from_ucj` does not reach
  `ucj_transform`. Pass the bound method directly.
- `initial_ucj_parameters` (plan:137) is numeric state on a block whose circuit does not
  depend on it. It is `None` for a directly constructed block, where the hook then has no
  start, and `dagger()` and `set_symbols()` deep-copy it unchanged (`_block.py:572`, `:585`),
  so a daggered block carries a K vector that no longer describes it. Returning
  `(block, k_vector)` from `from_t_amplitudes` would keep the block stateless; the `from_*`
  name has precedent in `SimpleBlock`'s alternate constructors (`_block.py:1497-1537`).

## Nits

- **N1.** `from_t_amplitudes` takes `t1` positionally in the Design (plan:83) and
  keyword-only in the sketch (plan:139); ffsim's is keyword-only. The sketch also lacks
  `target_qubits`, `name`, and ffsim's `tol=1e-8`, which sets the number of terms when
  `n_reps` is `None`; "ffsim's truncation" should state that default.
- **N2.** Naming. `norb` appears nowhere in `src/qarp`; the house names are
  `n_spatial_orbitals` and `n_orbitals`. `parametric` takes `prefix` beside `symbol_postfix`
  on `LUCJBlock` and `UCCBlock`. ffsim calls the selector `connectivity`, the plan `topology`.
- **N3.** The symbol naming scheme for `LUCJBlock` is not stated. It fixes the canonical
  order (§17) and the `FACTORIES` entry, so it belongs in the plan.
- **N4.** `with_final_orbital_rotation` only changes the K map: the circuit always has
  (L + 1) N² rotation symbols, so optimising raw symbols is always the with-F ansatz. Worth
  one sentence, as is the fact that `VQA`'s random default start in [0, 2π) is in angle space.
- **N5.** §18's three-level pattern ends with "one end-to-end consumer"
  (`qarp_conventions.md:1049-1051`), and its example is QPE. VQE and QSCI are blind to a
  global phase, so they do not exercise what the pattern is for. Add a small phase-sensitive
  consumer (a Hadamard test or QPE on L = 1, norb = 2), or say why the §6.1 row suffices.
- **N6.** The first-order UCCD row (plan:188) should assert that the residual scales as
  O(ε²) across two values of ε; a wrong prefactor gives an O(ε) error that a single
  tolerance can hide at small ε.
- **N7.** plan:55-56 says swapping to the chain layout "is the only way to avoid touching QARP
  conventions". An `OrbitalRotationBlock` on the spin-orbital-expanded matrix also stays in
  abab, as its own docstring prescribes (`orbital_rotation_block.py:91-93`), and the Jastrow
  needs no layout since `CP` is diagonal. It costs more (at N = 4, L = 1, roughly 224
  two-qubit gates against 144) and cannot tie α and β symbols. Drop "the only way".
- **N8.** Citations. In arXiv:2405.05068v3 the heavy-hex pattern is eq. 27 and the orbital
  permutation eqs. 28–32 (counted from the LaTeX source); the plan says eq. 26 (plan:94,
  :191) and eqs. 27–31 (plan:224).
  Robledo-Moreno's J has no factor ½; the plan follows ffsim's, so the docstring should say
  which.
- **N9.** `"linear"` (plan:95) is in neither ffsim nor the papers. Mark it as a qarp addition.
- **N10.** `n_ucj_parameters()` (plan:141) could be a property.

## Questions for the humans

- **Q1.** Is `parameter_transform` wanted as a general `VQA` feature? It is generic, but LUCJ
  is its only consumer and `gradient=True` is refused. A cheaper gradient than the optimiser's
  finite differences exists: the engine's analytic gradient times a classically differenced
  Jacobian of the K → angle map. That map is singular where the decomposition hits zeros,
  identity included.
- **Q2.** Licence. `from_t_amplitudes` reimplements ffsim's from its source (plan:85-87).
  Both are Apache-2.0; ffsim's header asks derivative works to keep the copyright notice and
  mark modifications. A docstring credit may not be enough; the repo keeps a `NOTICE` file.
- **Q3.** The case for the hook is the measurement that angle optimisation stalls 8–22 mEh
  high (plan:42), from uncommitted prototypes. ffsim itself ships an angle-parameterised
  operator (`variational/ucj_angles_spin_balanced.py`). Can the measurement be reproduced
  from something committed?
- **Q4.** `OrbitalRotationBlock` gains two modes in one class. `__init__` derives everything
  from `u` (`orbital_rotation_block.py:104-115`), so `parametric()` must bypass it and leaves
  `rotation_matrix` undefined; a real `u` keeps the QR chain (critical path 2N − 3) while a
  complex `u` gets depth N, switched at a 1e-10 imaginary tolerance. A separate parametric
  class that the numeric complex path binds would be simpler. Which do you want?
- **Q5.** §17 places the `FACTORIES` table in `test_symbols_contract.py`
  (`qarp_conventions.md:1026-1027`), and so does the guard's failure message
  (`test_symbols_contract.py:66-68`); it lives in `tests/strategies.py`
  (`test_symbols_contract.py:10-12`). A `to_do.md` item, not this PR.

## Not verified

- Motta et al., Chem. Sci. 14, 11213: Table 1 CP counts, eq. 14, the N = 6 {0, 5} exception,
  Figs. 6–9. The publisher refused automated access and no arXiv copy was found. From the
  plan's own rules the counts are 2(N − 1) same-spin CP plus N, ⌈N/2⌉ or ⌈N/4⌉ opposite-spin
  CP for square, hex and heavy-hex.
- The Sci. Adv. equation numbering of Robledo-Moreno et al.; only arXiv v3 was read.
- The LAPACK eigenvector differences in S4 are supported by the perturbation test, not run on
  two BLAS builds.
- Nothing was run against qarp's own gates or engine. The plan's 1e-15 prototype claims
  (plan:37-41) are the author's; an independent dense model agrees with them.
