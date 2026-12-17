# Add `LUCJBlock` — the local unitary cluster Jastrow ansatz, ffsim-exact

**Status:** Planned
**Author:** Jonathan Fetherolf (+ Claude Code)
**Date:** 2026-11-16
**Tier:** Structural
**Branch:** feature/lucj-block
**Green-lit:**
**Scope:**
- `src/qarp/blocks/_primitives/lucj_block.py` (new: `LUCJBlock`, `lucj_interaction_pairs`)
- `src/qarp/blocks/_primitives/__init__.py`, `src/qarp/blocks/__init__.py` (exports, `__all__`)
- `src/qarp/algorithms/_composite/vqa.py` (`parameter_transform` hook)
- `src/qarp/algorithms/_composite/vqe.py` (forward the keyword)
- `tests/test_blocks/test_primitives/test_lucj_block.py` (new)
- `tests/test_algorithms/test_composite/test_vqa.py`
- `tests/strategies.py` (`FACTORIES` entry for `LUCJBlock`, n_orbitals = 2)
- `tests/assets/lucj/generate.py`, `tests/assets/lucj/*.npz` (new: ffsim golden fixtures)
- `.pre-commit-config.yaml` (`forbidden-file-types`: exempt `tests/assets/lucj/*.npz`)
- `docs/contracts/qarp_conventions.md` (§17: the `parameter_transform` surface)
- `.github/workflows/nightly.yml` (bench job: one step running the live ffsim
  test; the maintainers may decline it)
- `docs/source/blocks.rst`, `docs/source/algorithms.rst`
- `examples/blocks/mwe_lucj.ipynb` (new)
- `CHANGELOG.md`, `docs/contributions/to_do.md`, `NOTICE` (ffsim attribution)
- `benchmarks/lucj_coordinates.py` (new: angle vs K-coordinate optimisation, `[bench]`)
- `docs/contributions/lucj_block_plan.md`, `docs/contributions/README.md` (this plan + index row)

---

## Why

qarp has QSCI/SQD (`qsci_plan.md`) but not the ansatz SQD was demonstrated with:
the local unitary cluster Jastrow (LUCJ) of Motta et al., [Chem. Sci. 14, 11213
(2023)](https://doi.org/10.1039/d3sc02516k), used by Robledo-Moreno et al.,
[Sci. Adv. 11, eadu9991 (2025)](https://doi.org/10.1126/sciadv.adu9991) for
N2, [2Fe-2S] and [4Fe-4S]. It is also a compact VQE ansatz that reaches FCI
where qUCCSD does not (Motta Figs. 6–9). Both papers' circuits come from ffsim,
so ffsim is the reference: same parameters must give the same state.

Pre-plan measurements (scratch prototypes):
- The planned circuit matches ffsim's LUCJ state to 1e-15 (H2O from t2/t1;
  random complex operators; square, heavy-hex and all-to-all pairs; L = 1, 2;
  open shell), through the basis map and sign below. Bound symbolic
  circuit equals numeric. Full unitary equals the first-principles oracle.
- Optimising gate angles from the CCSD start stalled 8–22 mEh above K-matrix
  coordinates in 4 of 6 runs (H2O, N2 at 1.1 and 2.0 Å; L-BFGS-B). Hence the
  K-coordinate hook below is necessary. This comparison is committed as
  `benchmarks/lucj_coordinates.py` so it can be reproduced.

## Design

**Register.** `LUCJBlock` is a pure unitary on the abab Jordan-Wigner register
(qubit 2p = α_p, 2p+1 = β_p), so it composes with `MappedONVStateBlock`, qarp
Hamiltonians and `QSCI` unchanged. The reference determinant is composed in
front by the user, as with `UCCBlock`. Inside, an odd-even fermionic-swap
network (FSWAP = SWAP·CZ, depth N−1) moves to the paper's chain layout
(α_p → p, β_p → N+p), the paper's circuit runs, and the inverse network moves
back. Child blocks therefore act in chain layout; the composite is the abab
unitary. aabb never reaches the public surface, so the register layout needs
no conventions edit.

**Circuit.** Spin-balanced UCJ with an optional final rotation F:
`F·Π_k U_k e^{iJ_k} U_k†` (ffsim `UCJOpSpinBalanced` order). Adjacent rotations
are merged: `R_0 = U_1†`, `R_k = U_{k+1}†U_k`, `R_L = F·U_L` (F = I if absent),
giving `R_L J_L … J_1 R_0` with L+1 rotations. Each `R_k` is the brickwork
below on the α chain and again, same symbols, on the β chain. `J_k` follows
ffsim's `exp(i Σ J^{στ}_ij n_iσ n_jτ / 2)` with `J^{αα} = J^{ββ}`: `CP(J_ij)` per same-spin pair i<j and per opposite-spin
pair (both orientations off the diagonal), `P(J_ii/2)` per same-spin diagonal.
`CP`/`P` are exactly `e^{iφ n n}`/`e^{iφ n}`, so the block is phase-exact
(§13) and controllable.

**Orbital rotations.** Two private helpers in `lucj_block.py`, composed from
existing `GivensBlock` and `PhaseShiftBlock`; `OrbitalRotationBlock` is
unchanged. One emits a fixed brickwork with symbols. In circuit order: first a
phase layer `P(φ_i)` on every mode, then N layers of nearest-neighbour pairs
(r, r+1), each `G(θ)` followed by `P(φ)` on mode r+1: N² parameters. The other
decomposes a unitary `u` into values for those symbols; gate positions are
fixed (no skipped rotations), so every `u` fits. The gate *positions* follow
ffsim's `GivensAnsatzOp`; the gates do not. ffsim emits `XXPlusYY(2θ, φ − π/2)`,
so qarp's circuit angles are not ffsim's angle parameters; only the K vector is
shared with ffsim.

**Parameters.** Circuit symbols are gate angles (§10, §13: one linear symbol
per gate). `LUCJBlock.parameter_map_from_ucj(params)` maps a K-coordinate vector
in ffsim's `UCJOpSpinBalanced.to_parameters` layout — orbital-rotation
generators and J entries — to `{symbol: angle}` via `U = expm(K)`, the merge
above and the brickwork decomposition. Deterministic; §17-safe (by name).
`symbol_postfix` disambiguates multiple blocks, and `replace_symbols` is
overridden to keep the role → symbol pairing in step, both as in `UCCBlock`.
Symbols for rotation k are `orb{k}_phase_{i}`, `orb{k}_theta_{g}`,
`orb{k}_phi_{g}`, and for Jastrow k `jaa{k}_{p}_{q}`, `jab{k}_{p}_{q}`, each
with `symbol_postfix`. The circuit always has L+1 rotations, so
`with_final_orbital_rotation` changes only the K map.

**CCSD start.** `LUCJBlock.from_t_amplitudes(t2, *, t1=None, n_reps=None,
interaction_pairs=None, tol=1e-8)` reimplements ffsim's
`UCJOpSpinBalanced.from_t_amplitudes` (double factorization of t2, ffsim's
ordering and truncation, t1 → final rotation), not vendored; ffsim's
copyright notice kept in `NOTICE`, the derived code marked as modified. It
returns `(block, UCJParameters)`, a frozen holder of the K vector. With F, a
bare K array has the circuit's symbol count and would bind silently as angles,
so `VQE` rejects `UCJParameters` without a transform and unwraps it with one.
Restricted closed-shell t2; n_orbitals and active space must match t2's.

**Interaction pairs.** Explicit `(pairs_aa, pairs_ab)`, upper-triangular, with
ffsim's semantics and validation (`None` = all pairs). `lucj_interaction_pairs(
topology, n_orbitals, *, max_ab_orbital=None)` returns the papers' pairs: same-spin
(p, p+1) plus opposite-spin diagonals p — `"square"` all p, `"hex"` even p,
`"heavy-hex"` p%4==0 (Motta eq. 14, Robledo-Moreno eq. 27; Motta's N=6 loop
exception {0, 5} noted, not used), `"linear"` {0}; `"all-to-all"` returns
`(None, None)`. `max_ab_orbital=16` gives Robledo-Moreno's cut.

**`VQA` hook.** `parameter_transform: Callable[[NDArray], Mapping[Symbol,
float]]`; the optimizer works on y. With a transform, `initial_parameters` is
required and positional in y (a mapping raises). It bypasses
`resolve_initial_parameters`; instead, construction checks that the keys of
`transform(initial_parameters)` equal `set(ket.symbols)`. The objective,
`optimal_parameters` and `final_block` all bind through one `_bind(x)`.
`optimal_transform_parameters` (y\*) is a property that raises before `run()`.
`gradient=True` with a transform raises (open item). `VQE` forwards the
keyword; `QAOA` builds its own ansatz and does not; the other variational
algorithms have their own `run()` and don't get it.

**Conventions edit (§17).** The hook makes y-space a second documented
exception to "every positional parameter vector aligns to `.symbols`", beside
VFF. The invariant sentence gains "except the documented surfaces below (VFF,
`parameter_transform`)", and a bullet after VFF's reads:

> `VQE(parameter_transform=f)`: the optimizer works in `f`'s own coordinates
> y. `initial_parameters` is a required positional vector in y, or a
> `UCJParameters`, which is unwrapped (a mapping is rejected); `res.x` is y\*.
> Binding stays by name, since `f(y)` returns a `{symbol: value}` map.
> `optimal_parameters` remains the symbol-keyed circuit map;
> `optimal_transform_parameters` holds y\*.

`run()` returns `(E, y*)`, consistent with `res.x`.

**Basis map and sign.** ffsim stores a state as a matrix over (α string,
β string), with ffsim's string addressing, and builds each determinant as all
α creators then all β, ascending. qarp's basis state for an ONV is
`a†_0^{n_0} a†_1^{n_1} … |vac⟩`, ascending in abab, at LSB index Σ n_i 2^i.
Reordering the same determinant D between the two conventions gives
`s(D) = (−1)^{#(p<q): β_p and α_q occupied}`. Both sides normalise their own
reference to +1, so `ψ_qarp[idx(D)] = s(D₀) · s(D) · ψ_ffsim[D]`, with D₀ the
reference. The sign is per determinant, not global: energies cannot see it,
states can. Fixtures stay in ffsim's native layout; the conversion lives in a
test helper, not in `generate.py`, and has its own test on the HF state and one
single excitation, so a converter bug cannot hide behind a matching sign error.

**Limits.** Spin-balanced only, Jordan-Wigner only, numeric initialiser from
restricted t2 only.

## API sketch

```python
def lucj_interaction_pairs(
    topology: Literal["square", "hex", "heavy-hex", "linear", "all-to-all"],
    n_orbitals: int,
    *,
    max_ab_orbital: int | None = None,
) -> tuple[list[tuple[int, int]] | None, list[tuple[int, int]] | None]: ...

class LUCJBlock(CompositeBlockBase):
    def __init__(
        self,
        n_orbitals: int,
        n_reps: int,
        *,
        interaction_pairs: tuple[list[tuple[int, int]] | None,
                                 list[tuple[int, int]] | None] | None = None,
        with_final_orbital_rotation: bool = False,
        symbol_postfix: str = "",
        target_qubits: list[int] | None = None,
        name: str = "LUCJ",
    ): ...                                    # n_qubits = 2 * n_orbitals
    @classmethod
    def from_t_amplitudes(cls, t2, *, t1=None, n_reps=None, interaction_pairs=None,
                          tol=1e-8, symbol_postfix="") -> tuple["LUCJBlock", "UCJParameters"]: ...
    @property
    def n_ucj_parameters(self) -> int: ...    # == ffsim UCJOpSpinBalanced.n_params
    def parameter_map_from_ucj(self, params: NDArray) -> dict[Symbol, float]: ...

@dataclass(frozen=True)
class UCJParameters:                          # not array-like on purpose
    vector: NDArray                           # ffsim UCJOpSpinBalanced.to_parameters layout

class VQA(CompositeAlgorithm):
    def __init__(..., parameter_transform: Callable[[NDArray], Mapping[Symbol, float]] | None = None): ...
    @property
    def optimal_transform_parameters(self) -> NDArray: ...  # y*; raises before run()
```

Typical use:

```python
ansatz, k0 = LUCJBlock.from_t_amplitudes(ccsd.t2, t1=ccsd.t1, n_reps=2,
                                         interaction_pairs=lucj_interaction_pairs("square", n_orbitals))
ket = CompositeBlock([MappedONVStateBlock(onv_from_mf(mf), JordanWigner()), ansatz])
vqe = VQE(hamiltonian, ket, initial_parameters=k0,
          parameter_transform=ansatz.parameter_map_from_ucj, optimizer=ScipyOptimizer("L-BFGS-B"))
```

## Test plan

pyscf rows use `tests/pyscf_recipes.py`. Parametrise over plain specs; build
qarpx objects in the test body. ffsim fixtures are generated by
`tests/assets/lucj/generate.py` (needs ffsim, via `pip install -e ".[bench]"`;
version stamped in each file) and stored in ffsim's native layout, so they run
in every PR without ffsim. Each fixture stores the t1/t2 it was built from and
names geometry, basis and frozen core.

| Test | Oracle | Location |
|---|---|---|
| Brickwork bound to the decomposition of `u`, random complex (det ≠ 1 included) and structured (identity, diagonal phases, a permutation, real orthogonal): full unitary, exact equality | `thouless_unitary` (ladder-matrix `expm(logm u)`) | `test_lucj_block.py` |
| LUCJ full unitary, numeric parameters: square, heavy-hex, all-to-all; L = 1, 2; with and without F; n_orbitals = 1 and odd n_orbitals | unmerged product `F·Π U_k e^{iJ_k} U_k†` built from ladder matrices directly in abab (shares neither the merge nor the FSWAP network), exact | `test_lucj_block.py` |
| LUCJ under `ControlledBlock` | §6.1 analytic matrix | `test_lucj_block.py` |
| Hadamard test on LUCJ (L = 1, n_orbitals = 2), end to end through an engine (§18 consumer) | ⟨ψ\|U\|ψ⟩ from the oracle unitary | `test_lucj_block.py` |
| LUCJ with a `target_qubits` offset in a larger register, and `dagger()` | embedded unitary / adjoint of the oracle above | `test_lucj_block.py` |
| Jastrow `CP` counts per topology | Motta Table 1 | `test_lucj_block.py` |
| Zero parameters give the identity; N and Sz conserved | analytic | `test_lucj_block.py` |
| ffsim → qarp basis converter: HF state and one single excitation land on the right index with the right sign | hand-built determinants, analytic `s(D)` | `test_lucj_block.py` |
| Same K vector gives ffsim's state (through the converter) and energy, closed and open shell | golden ffsim fixtures | `test_lucj_block.py` |
| Same, live, when ffsim is installed; runs in the nightly `[bench]` job | ffsim via `importorskip` | `test_lucj_block.py` |
| `from_t_amplitudes` on the fixture's stored t1/t2 gives ffsim's state (through the converter) and energy, for H2O and for N2 at `n_reps` ≤ 2; with t1; `n_reps` beyond the factorization (identity padding) | golden ffsim fixtures | `test_lucj_block.py` |
| Untruncated factors reconstruct t2 | double-factorization identity (analytic) | `test_lucj_block.py` |
| Scaled-down t2, all-to-all, full rank: doubles amplitudes equal t2 to first order; residual scales as O(ε²) over two ε | first-order UCCD (analytic) | `test_lucj_block.py` |
| H2 (2e,2o), L = 1, all-to-all, with F: VQE reaches FCI to 1e-8 | pyscf FCI (Motta Fig. 9) | `test_lucj_block.py` |
| Engine gradient w.r.t. shared angle symbols | central finite difference of the energy | `test_lucj_block.py` |
| `lucj_interaction_pairs` lists, including `max_ab_orbital` | Motta eq. 14, Robledo-Moreno eq. 27 | `test_lucj_block.py` |
| Invalid pairs, `n_reps`, t2 shape, wrong-length K vector raise | contract (ffsim's rules) | `test_lucj_block.py` |
| Symbol contract (sorted tuple, postfix, rename) | §17 registry | `tests/strategies.py` `FACTORIES` |
| `parameter_map_from_ucj` keys equal `set(block.symbols)` after `replace_symbols`, and for two blocks with different `symbol_postfix` in one ket | contract | `test_lucj_block.py` |
| Hook with x = 2y on a one-parameter ansatz | analytic optimum | `test_vqa.py` |
| `VQE(..., parameter_transform=...)` forwards the keyword | contract | `test_vqa.py` |
| LUCJ with F (K length = symbol count): objective at y equals the engine energy at `transform(y)`; `optimal_parameters == transform(y*)`; `final_block` bound to `transform(y*)`; `run()` returns y\* | engine energy at the transformed map | `test_vqa.py` |
| With a transform: mapping `initial_parameters` raises; transform keys ≠ `set(ket.symbols)` raises, naming the symbols; `optimal_transform_parameters` raises before `run()` | contract | `test_vqa.py` |
| `UCJParameters` without a transform raises `TypeError`; with one it is unwrapped | contract | `test_vqa.py` |
| Hook + LUCJ on H2O, `n_reps` = 1, from the CCSD start: `E_FCI ≤ E_opt < E(K₀)`; marked `slow` | pyscf FCI and the starting energy | `test_vqa.py` |
| `gradient=True` with a transform raises | contract | `test_vqa.py` |

## Phases

One PR, one phase.

### Implementation

- [ ] Private brickwork helpers (emit, decompose)
- [ ] `LUCJBlock`: swap networks, merged rotations, Jastrow, symbols, `parameter_map_from_ucj`
- [ ] `LUCJBlock.from_t_amplitudes`
- [ ] `lucj_interaction_pairs`
- [ ] `VQA.parameter_transform`, forwarded by `VQE`; `qarp_conventions.md` §17 edit
- [ ] Nightly `[bench]` step for the live ffsim test
- [ ] Exports and `__all__`; `FACTORIES` entry
- [ ] ffsim fixture generator and fixtures; pre-commit exemption for them
- [ ] Test rows above
- [ ] `docs/source/blocks.rst` (LUCJ section), `docs/source/algorithms.rst` (hook)
- [ ] `examples/blocks/mwe_lucj.ipynb`: VQE from the CCSD start in K coordinates; SQD through `QSCI`
- [ ] `CHANGELOG.md`; `NOTICE`; `benchmarks/lucj_coordinates.py`
- [ ] `to_do.md` entries: 2-CX Givens/FSWAP decompositions; §17 and the
      `test_symbols_contract.py` failure message place `FACTORIES` in the wrong file

## Open items

- Exact K-coordinate gradient: the engine's analytic gradient times a
  finite-difference Jacobian of the K → angle map (singular where the
  decomposition hits zero angles, identity included), or forward/back-propagated
  states via `Block.statevector`, or an engine adjoint extension.
- Opt-in chain-layout register (drop the swap networks) for hardware SQD; needs
  a conventions edit.
- Robledo-Moreno's orbital permutation to place the largest `J^{αβ}` on kept
  pairs (eqs. 28–32).
- Motta's bootstrapping (all-to-all → square → hex → heavy-hex): a helper that
  remaps a converged K vector onto another interaction-pair set.
- Spin-unbalanced UCJ (ffsim `UCJOpSpinUnbalanced`).
- A public complex/parametric orbital-rotation block, promoted from the LUCJ
  brickwork helpers when a second consumer appears (e.g. a complex
  `SlaterDeterminantBlock`).
- `parameter_transform` on `QAOA`, for the Fourier parameterization (Zhou et
  al., PRX 10, 021067 (2020)): few Fourier coefficients mapped to per-layer
  (γ, β). Needs a y-space meaning for QAOA's zero-start nudge.

## Deviations log

- (empty — deviations from the green-lit plan are declared in the PR's
  "Deviations from plan" section and folded back here before merge; silent
  drift is the violation)
