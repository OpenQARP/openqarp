# Respect PySCF integral settings and extract active spaces directly

**Status:** Landed
**Author:** Antonio Márquez Romero (+ Codex)
**Date:** 2026-11-16
**Updated:** 2026-12-14
**Tier:** Standard
**Branch:** `fix/molecular_integrals`
**Green-lit:** 2026-12-11, plan blob 3cf8be6619c511d51ee9c8cae75a3acd6c972075
**Scope:**

- `docs/contributions/molecular_integrals_plan.md` (this plan)
- `docs/contributions/README.md` (index row)
- `src/qarp/operators/pyscf.py` (backend selection and direct active-space extraction)
- `src/qarp/operators/integrals.py` (reduction docstrings only)
- `tests/test_operators/test_pyscf_helpers.py` (adapter regressions and extraction guards)
- `tests/test_operators/test_active_space.py` (DF frozen-core reduction oracles)
- `docs/source/operators.rst` (integral settings, scaling and reference extraction)
- `examples/operators/mwe_density_fitted_active_space.ipynb` (new executable example)
- `CHANGELOG.md` (Unreleased fix entry)

---

## Why

Comparing QARP Hamiltonians with density-fitted CASCI revealed that
`integrals_from_mf` recomputes conventional two-electron integrals from
`mf.mol`, even when the supplied HF object uses density fitting. The unrestricted
adapter does the same. This can produce a different Hamiltonian from the CASCI
reference and also bypasses user-supplied AO integrals in `mf._eri`.

The investigation on PySCF 2.14.0 reproduced a difference of
`-8.379006e-6` hartree for LiH at 1.6 angstrom, cc-pVDZ, Weigend auxiliary basis,
CAS(2 electrons, 3 orbitals). Building the QARP operator from that DF-CASCI
object's effective integrals reproduced its energy to numerical precision.
The conventional calculation agreed within `1e-14` hartree. These are incident
measurements, not portable hard-coded energy expectations.

`active_space_from_mf` currently calls `integrals_from_mf` and then
`active_space_integrals`, materializing the full `N_MO**4` tensor before reducing
it. The generic reducer itself only consumes supplied arrays and folds frozen
cores into the constant and one-electron term; it does not compute integrals.

## Design

Keep chemistry extraction in `qarp.operators.pyscf` and the driver-independent
array reductions in `qarp.operators.integrals`. Follow conventions §§1, 15 and
18: abab spin orbitals and LSB operators, lazy optional imports, independent
numerical oracles, and an executed example. No convention changes are needed;
blocks, engines and symbol binding (§§13, 14, 17) are unaffected. The landed
repository-layout plan supplies the current `src/` paths. The planned QSCI and
measurement-layout contributions need no implementation dependency; reconcile
their shared narrative documentation when rebasing.

**Full-space extraction.** Share a private AO-to-MO dispatch within `pyscf.py`:

1. Follow PySCF's density-fitting check, `isinstance(mf, df.df_jk._DFHF) and
   mf.with_df`. Use the configured object's `ao2mo` method to retain its
   auxiliary basis and factors/files. Propagate errors from that object.
2. Otherwise transform `mf._eri` when it is available, respecting supplied or
   cached AO integrals.
3. Otherwise transform from `mf.mol`, preserving the conventional fallback.

COSX uses the conventional integral source on the supplied orbitals.

Request unpacked output (`compact=False`) and return dense chemists'-notation
tensors with the existing shapes. Apply the dispatch to restricted integrals
and all three UHF blocks, including `(alpha, alpha, beta, beta)`. Preserve the
existing one-electron and nuclear terms. `fermion_operator_from_mf` inherits
the fix. Full-space output still necessarily requires quartic MO storage.

**Active-space extraction.** In `active_space_from_mf`, validate the contiguous
frozen-core window before expensive work: nonnegative counts, active electrons
within the total, even frozen-electron count, sufficient active orbitals, and
`ncore + active_orbitals <= nmo`. Preserve existing valid inputs and ONV layout.
Construct `pyscf.mcscf.CASCI(mf, active_orbitals, active_electrons)` using the
public factory so its conventional/DF dispatch follows PySCF. Reuse the supplied
DF object explicitly if required by a supported PySCF version. Extract
`get_h1eff(mf.mo_coeff)` and `get_h2eff(mf.mo_coeff)` without calling SCF, CASCI
`kernel`, or orbital optimization. Restore the two-electron result with
`ao2mo.restore(1, ..., active_orbitals)`.

The returned constant already includes nuclear repulsion and the frozen-core
energy. Both it and the effective one-electron matrix must use the same
conventional/DF Hamiltonian as the active two-electron tensor. Only active MO
columns reach the two-electron transformation. PySCF computes the core potential
in the AO basis; this avoids a full MO tensor but does not eliminate AO/DF work
or the returned `N_active**4` tensor. Construct the reference ONV from the
remaining alpha/beta counts after freezing the core, preserving ROHF spin.
For COSX inputs, use PySCF's `undo_sgx()` view in CASCI so that the core J/K
contraction and active tensor use the same exact integral source. The supplied
MO order determines the tensors. The reference ONV represents the HF
determinant only if each spin's occupied orbitals precede its virtual orbitals.

The extraction mechanism follows PySCF's [CASCI getters](
https://pyscf.org/_modules/pyscf/mcscf/casci.html) and [DF-CASCI implementation](
https://pyscf.org/_modules/pyscf/mcscf/df.html). Test the supported PySCF range
(`>=2.10`), including its lower bound, rather than relying solely on 2.14.0.

**Documentation and boundaries.** Explain the behavior change for DF inputs,
the difference between extraction and array reduction, and the remaining dense
storage cost. Label the inline `ao2mo.full(mf.mol, ...)` recipe as conventional
integrals rather than describing it as equivalent to every adapter input.
Document extracting all three terms from the actual reference CASCI/CASSCF
object when it uses different orbitals or fitting settings from `mf`.
Include the core constant exactly once and compare in the same spin sector.

This contribution covers real molecular restricted HF/ROHF extraction, restricted
active spaces, and full-space UHF extraction. It adds no general promise to
reproduce every SCF setting: J-only fitting (`only_dfj=True`) mixes fitted J and
exact K, so its HF energy need not equal a determinant expectation of the fully
DF Hamiltonian. State that distinction explicitly. Periodic, complex/spinor,
DFT functional energies, embedding corrections and a new direct UHF active-space
API are outside this contribution. Generic reducers continue to accept already
prepared conventional or DF tensors without knowing their provenance.

## API sketch

Existing public signatures and return structures remain:

```python
def integrals_from_mf(mf: Any) -> tuple[float, NDArray, NDArray]: ...

def unrestricted_integrals_from_mf(
    mf: Any,
) -> tuple[float, tuple[NDArray, NDArray], tuple[NDArray, NDArray, NDArray]]: ...

def active_space_from_mf(
    mf: Any, active_electrons: int, active_orbitals: int
) -> tuple[tuple[float, NDArray, NDArray], Onv]: ...
```

No new public helper or integral-mode flag. The reference-object recipe uses
existing APIs:

```python
from pyscf import ao2mo
from qarp.operators.integrals import restricted_integrals_to_fermion_operator

# mc is the reference restricted CASCI/CASSCF object, with its selected orbitals.
mo = mc.mo_coeff
h1, constant = mc.get_h1eff(mo)
h2 = ao2mo.restore(1, mc.get_h2eff(mo), mc.ncas)
hamiltonian = restricted_integrals_to_fermion_operator(float(constant), h1, h2)
```

## Test plan

Use converged small molecules, `rtol=0`, integral tolerances of `1e-10` and
energy tolerances of `1e-9` hartree, tightening solver convergence accordingly.
Keep the LiH/cc-pVDZ/Weigend CAS(2,3) incident as a named regression alongside
parameterized conventional/DF cases. Hold orbitals fixed for tensor comparisons;
disable CASCI canonicalization or retain the input coefficient matrix. Build
qarpx objects inside tests. Guard numerical tests when PySCF is absent.

| Test | Oracle | Location |
|---|---|---|
| Restricted DF integrals use the configured auxiliary basis/factors, including when `_eri` also exists; conventional fallback remains correct | Independently transform AO DF factors and contract `sum_L B[L,p,q] B[L,r,s]`; conventional AO tensor contracted with NumPy | `tests/test_operators/test_pyscf_helpers.py` |
| UHF DF blocks include the correct cross-spin block | Separate alpha/beta transformations of AO DF factors and their NumPy contractions; UHF determinant expectation agrees with fully DF PySCF HF | `tests/test_operators/test_pyscf_helpers.py` |
| Custom `_eri` takes precedence over molecular recomputation with DF disabled (`with_df=None` included) | Deliberately modified symmetric AO tensor with direct NumPy MO contraction; CASCI effective integrals for the same custom Hamiltonian | `tests/test_operators/test_pyscf_helpers.py` |
| Conventional RHF/ROHF/UHF behavior and reference ONVs remain correct | Existing independent HF/FCI oracles and analytic occupation patterns, retained | `tests/test_operators/test_pyscf_helpers.py` |
| COSX yields exact restricted, unrestricted and frozen-core active-space integrals on the supplied orbitals | Direct AO-to-MO contractions, including the core contribution from the exact Coulomb and exchange terms | `tests/test_operators/test_pyscf_helpers.py` |
| Direct active extraction agrees term by term for conventional/DF inputs, frozen cores and no core | PySCF CASCI effective terms, an independent AO factor contraction for the no-core DF tensor, and QARP operator eigenenergy versus independently run CASCI in fixed `(n_alpha, n_beta)` sector | `tests/test_operators/test_pyscf_helpers.py` |
| Orbital permutations crossing the active/external boundary are honored without changing the supplied MO coefficients | PySCF CASCI effective terms and independent AO-to-MO contractions over explicitly permuted columns. With the occupied orbital moved outside the active window, the ONV still fills the lowest active indices. | `tests/test_operators/test_pyscf_helpers.py` |
| Named LiH incident: fully DF Hamiltonian matches DF-CASCI; changing the auxiliary basis is respected | Independently run DF-CASCI total energies; conventional recomputation on the same DF orbitals is a negative control exceeding the energy tolerance | `tests/test_operators/test_pyscf_helpers.py` |
| Generic restricted/unrestricted frozen-core reductions also accept DF tensors | PySCF effective core/one-electron terms for supported reference cases; direct factor contractions for active two-electron blocks | `tests/test_operators/test_active_space.py` |
| Active extraction never builds full-MO ERIs or runs an electronic solver | Instrument conventional and DF transformations to require `ncas` MO columns; make `integrals_from_mf` and solver kernels fail if called (structural guard, additional to energy oracles) | `tests/test_operators/test_pyscf_helpers.py` |
| Invalid active-space counts/windows fail before integral transformation; optional dependency remains lazy | Explicit count/window rules and an import-blocked missing-PySCF test | `tests/test_operators/test_pyscf_helpers.py` |
| Notebook demonstrates DF extraction and extraction from the reference object | QARP sector eigenenergy versus PySCF DF-CASCI total energy | `examples/operators/mwe_density_fitted_active_space.ipynb` |

## Phases

### Phase 1 — Honor the full-space integral source

- [x] *(2026-11-17)* Add the restricted/UHF DF and custom-AO regressions with independent oracles.
- [x] *(2026-11-17)* Implement private dispatch and update adapter docstrings; retain conventional tests.

### Phase 2 — Extract active-space integrals directly

- [x] *(2026-11-17)* Replace full-space extraction/reduction with validated CASCI effective getters.
- [x] *(2026-11-17)* Add the named incident, frozen/no-core and ROHF cases, fixed-sector energy
  comparisons, and guards against full-MO transformations and solver calls.
- [x] *(2026-11-17)* Check generic DF tensor reductions without changing their numerical algorithms.

### Phase 3 — Document and validate the behavior

- [x] *(2026-11-17)* Update narrative docs and reducer docstrings; add the executable notebook and
  changelog entry, including the DF behavior change and J-only fitting limitation.
- [x] *(2026-11-17)* Run the two affected operator test modules and existing integral tests in the
  checkout's `.venv`; run the new notebook with `pytest --nbmake` and
  `SKBUILD_EDITABLE_VERBOSE=0`.
- [x] *(2026-11-17)* Run Ruff, mypy and documentation code checks appropriate to the edited files;
  verify >=80% changed-line coverage and retain the coverage floor. Check numerical
  regressions on PySCF 2.10 and the development environment's version.
- [x] *(2026-12-14)* Record the reviewer's green-light in the plan header and
  complete the Planned PR checklist before requesting final implementation review.

## Deviations log

- Implementation of Phases 1–3 preceded the green-light on 2026-11-17. The PR
  opened ready on 2026-11-18. The reviewer agreed to cover both gates in this PR.
- The plan was changed from Standard to Trivial on 2026-11-18, and this log
  was removed. The Standard tier and log were restored during review.
- Active reference ONVs retain alpha/beta counts after freezing the core.
  High-spin ROHF references previously received a low-spin ONV. The Li and C
  regressions check the retained spin counts.
- The active/external permutation row was added after the initial plan commit.
  Review added the independent AO contraction and the ONV assertion for a
  permutation that moves an occupied orbital outside the active window.
- Experimental ADAPT diagnostics, optimizer-result handling, pool extension,
  and their tests, docs and example were removed on 2026-11-17 as separate work.
- Review tightened density-fitting detection to match PySCF and added exact
  COSX regressions for all three extraction functions. It also added an
  independent factor contraction for the no-core DF regression.

## Local validation

Integral-only scope validated after removing the broader experimental changes:

- PySCF 2.14.0 chemistry, unchanged ADAPT regressions and documentation checks:
  104 passed.
- PySCF 2.10.0 chemistry compatibility: 62 passed, using an isolated wheel under
  `/tmp`; the checkout's `.venv` retains PySCF 2.14.0.
- The density-fitting notebook passes `pytest --nbmake` (1 passed). Jupyter
  requires local sockets and was run outside the sandbox.
- Ruff lint/format and mypy over all 528 source/test files pass.
- Changed-line coverage meets the unchanged 80% gate. Coverage uses
  `--cov=src/qarp`, because package-name-only coverage collected no data in this
  environment. No dependency requirement or coverage gate was changed.
- The editable installation was rebuilt against `src/qarpx` after the layout
  move. The full default suite was exercised on the earlier, broader working
  tree; the current reduced scope was checked with the targeted run above.

Review validation on 2026-12-11 after rebasing onto `develop`:

- The PySCF helper, active-space, and integral suites each ran as one set on
  PySCF 2.10.0 and 2.14.0, with 65 tests passing on each version.
- The chemistry run covered all 29 changed executable lines in the PySCF
  adapter. Ruff, mypy, the documentation checks, and the notebook passed.
