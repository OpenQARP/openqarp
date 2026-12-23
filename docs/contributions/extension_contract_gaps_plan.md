# Close five extension-contract gaps a first external engine found

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-22
**Tier:** Structural
**Branch:** improvement/extension-contract-gaps
**Green-lit:** 2026-12-23 by the author, in place of the usual review, plan blob
`5da9334294c8e7851dad823f2fa4ff7bee8e9aea`
**Scope:**
- `src/qarp/engines/_engine.py` (`_default_gradient_method` documented as a hook),
  `src/qarp/engines/_gradients.py` (the hook's result checked, groups per method,
  `"default"`'s options, `gradient_options_for`), `src/qarp/engines/__init__.py` and
  `src/qarp/engines/_exact.py` (new: the public `exact_result`).
- `src/qarp/algorithms/_composite/vqa.py`, `vqe.py`, `qaoa.py`, `ssvqe.py`, `vqd.py`,
  `adapt_vqe.py`, `adapt_vqd.py`, `pce.py` (`gradient_options`).
- `docs/contracts/qarp_conventions.md` (§14 noise handle; §20 surface list, hook table
  and noise rule), `docs/source/extensions.rst` (the new hook and helper),
  `docs/source/gradients.rst` (`gradient_options`, the `"default"` row), `CHANGELOG.md`.
- Example: `examples/engines/mwe_extension_engine.ipynb` (the hook and `gradient_options`
  on its finite-difference engine).
- Tests: `tests/test_engines/test_extension_contract.py`, `tests/minimal_engine.py`
  (the reference consumer serves EXACT through `exact_result`),
  `tests/test_engines/test_exact_result.py` (new),
  `tests/test_algorithms/test_gradient_options.py` (new).
- Records: `docs/contributions/extension_contract_gaps_plan.md` (this file),
  `docs/contributions/README.md` (index row), `docs/contributions/to_do.md` (the
  simulator's two meanings of an unrecorded `Measure`, its missing qubit bounds, and
  four smaller items the review found).

---

## Why

The first engine built outside this repository on the extension contract (§20), an
engine whose analog rotation errors depend on the rotation angle, hit five gaps that
0.2.1 still has:

- **G1.**  `"default"` resolves to adjoint when eligible, else to parameter shift, "which
  must then be declared" (§20 hook table).  An engine whose noise depends on the
  parameters declares only finite differences and SPSA (§20), so `"default"` and
  `VQA(gradient=True)` raise `CapabilityError` on it, and no hook lets it name another
  default.  `Engine._default_gradient_method` holds the policy but is internal.
- **G2.**  §20's `qarpx` list names `route`, `compile_for_device`, `Transpiler` and
  `Device` but not what using them needs: `RoutingOptions`, `RoutingResult`,
  `qx.CompiledCircuit`, `Architecture`, the `Device` and `Transpiler` members, and
  `PauliChannelTable.two_qubit` and `+`.  A patch release may rename them.
- **G3.**  §14 says "the live handle is `engine.noise_model`", and the base's noiseless
  guard reads that attribute.  An engine whose noise is its own model must avoid the name,
  or the guard tells its users to disable it, which does not help an engine without
  amplitudes.  §14 does not say so.
- **G4.**  `QarpSimulator.statevector` rejects a recorded Measure.  The base strips
  terminal measures in `_exact_result`, which is private, so an extension that needs exact
  distributions re-implements the stripping.
- **G8.**  `VQA` and the other variational algorithms call `run_gradient` with no
  `options`, so a sampling engine's finite differences run at `fd_eps = 1e-5` and SPSA at
  `spsa_c0 = 1e-2`, where shot noise swamps the gradient: at 2000 shots a gradient whose
  true value is −0.39 carries noise of about ±600.

Three more gaps that engine hit are already recorded in `to_do.md` (*check_engine on a
noisy engine checks no value*, *A noiseless sampling-only engine*, *Rebuilding a simulator
result with no cbits*); they are not in this plan.

## Design

- **G1: a documented hook.**  `_default_gradient_method(prim) -> str` joins §20's hook
  table as "optional; default: adjoint when declared, amplitudes are provided and the
  primitive is eligible, else parameter shift".  It returns a concrete method, never
  `"default"`: `resolve_method` raises `CapabilityError` naming the hook for `"default"`
  or an unknown name, and for a method not in `gradient_methods`.  It may return a
  different method per primitive; `compute_gradients` differentiates each method's
  primitives as one group, passing each group only the options its method takes.  For
  `"default"`, `run_gradient` checks the options against the union of the resolved
  methods.  The `gradient_methods` row says `"default"` resolves through the hook.  The
  signature joins the pinned table of `test_extension_contract.py`.  In-tree engines
  resolve as before.
- **G2: the surface list.**  §20's `qarpx` bullet adds `Architecture` (constructor,
  `n_qubits`, `edges`), `RoutingOptions` (constructor, `arch`, `directedness`,
  `initial_mapping`), `RoutingResult` and `qx.CompiledCircuit` (`commands`,
  `initial_logical_to_physical`, `final_logical_to_physical`; distinct from
  `qarp.engines.CompiledCircuit`), the `Device` constructor and members (`n_qubits`,
  `architecture`, `noise_model`, `gate_set`, `directedness`, `check_fits`), `Transpiler`
  (constructor, `transpile`, `transpile_and_optimize`), `PauliChannelTable` (constructor,
  `two_qubit`, `+`, `len`) and `NoiseModel.enabled`.  A test parses §20's bullet and
  checks every name against the stub and the live module.
- **G3: the noise handle.**  §14's sentence becomes: in-tree engines copy their
  `qx.NoiseModel` at construction and expose the live one as `engine.noise_model`; the
  base's noiseless guard reads that attribute when present.  §20 gains the rule that an
  engine whose noise is not a `qx.NoiseModel` names its own model differently, because
  the base reads `noise_model` to refuse noiseless-only primitives.
- **G4: `qarp.engines.exact_result`.**  A public function in a new module `_exact.py`,
  exported from `qarp.engines`:
  `exact_result(commands, n_qubits, *, simulator=None, initial_state=None) -> ExactResult`.
  It raises `ValueError` when a command acts outside `n_qubits`, and its own
  `CapabilityError`, naming the command the shared `_find_true_mcm` finds, on a true
  mid-circuit operation.  It then calls the base's private `_exact_result`, which strips
  terminal Measure and Barrier and prunes each probability below 1e-12, so the public
  helper and `n_shots=EXACT` cannot drift; the total falls short of 1 by at most
  `2**n_qubits * 1e-12`.  `simulator` is any object with `statevector(commands,
  n_qubits)` (a `Protocol`), a fresh `qx.QarpSimulator()` by default.  §20's surface
  list gains it through `__all__`.
- **G8: `gradient_options`.**  `VQA`, `VQE`, `QAOA`, `SSVQE`, `VQD`, `AdaptVQE` (which
  forwards it to its inner VQE), `AdaptVQD`, `PCE` and `cPCE` take
  `gradient_options: Optional[Mapping[str, Any]] = None`, last, and pass a copy as
  `options=` to every `run_gradient` call; `iterativePCE` forwards it through its PCE
  arguments.  `run_gradient` checks the names at the first gradient call.  Given without
  a gradient method it is a `ValueError` at construction, and so is `spsa_seed`: one
  fixed seed would draw the same SPSA direction at every iteration, while the engine's
  seed advances.  `docs/source/gradients.rst` documents it, and
  `examples/engines/mwe_extension_engine.ipynb` shows the hook and a VQE with it on a
  finite-difference engine.

## API sketch

```python
class Engine:
    def _default_gradient_method(self, prim: Runnable) -> str:
        """Extension hook (optional): the method "default" resolves to for prim."""


def exact_result(
    commands: Sequence[qx.Command],
    n_qubits: int,
    *,
    simulator: Optional[qx.QarpSimulator] = None,
    initial_state: Optional[np.ndarray] = None,
) -> ExactResult: ...


class VQA:
    def __init__(self, ..., gradient: Union[bool, str] = False,
                 gradient_options: Optional[Mapping[str, Any]] = None, ...): ...
```

## Test plan

| Test | Oracle | Location |
|---|---|---|
| `_default_gradient_method` signature is pinned | the pinned table | `tests/test_engines/test_extension_contract.py` |
| A minimal engine that declares only finite differences and overrides the hook to return it: `run_gradient(method="default")` returns the finite-difference gradient of ⟨Z⟩ = cos θ | analytic −sin θ, within the FD truncation bound | `tests/test_engines/test_extension_contract.py` |
| An override that returns an undeclared method, `"default"` or an unknown name raises `CapabilityError` | the stated rule | `tests/test_engines/test_extension_contract.py` |
| A hook that picks finite differences, SPSA and parameter shift for three primitives, with `fd_eps` and `spsa_c0` set: each gets its own method and step | exact central differences of cos θ at each step, and cos θ | `tests/test_engines/test_extension_contract.py` |
| `QarpEngine`'s `"default"` is unchanged (adjoint on a statevector primitive, parameter shift on a sampled one) | the stated rule | `tests/test_engines/test_extension_contract.py` |
| `exact_result` on a circuit with terminal measures, unrecorded measures and barriers | numpy statevector of the unitary prefix, \|ψ\|² | `tests/test_engines/test_exact_result.py` |
| `exact_result` raises `CapabilityError` on a gate after a recorded Measure, a Reset and a branch | the stated rule | `tests/test_engines/test_exact_result.py` |
| `exact_result` with `initial_state` | numpy | `tests/test_engines/test_exact_result.py` |
| `exact_result` raises `ValueError` on a command at or above `n_qubits` | the stated rule | `tests/test_engines/test_exact_result.py` |
| `QarpEngine` at `n_shots=EXACT` gives the same result as before (it calls the shared code) | numpy statevector | `tests/test_engines/test_exact_result.py` |
| `VQE(gradient="finite-diff", gradient_options={"fd_eps": ...})` passes the step to `run_gradient` | a spy on `run_gradient` receives the same options | `tests/test_algorithms/test_gradient_options.py` |
| Each of `VQA`'s subclasses, `SSVQE`, `VQD`, `AdaptVQE`, `AdaptVQD`, `PCE`, `cPCE` and `iterativePCE` forwards `gradient_options` | the same spy | `tests/test_algorithms/test_gradient_options.py` |
| A finite-difference VQE on a sampling engine at `fd_eps = 0.05` uses that step and reaches the ground energy; on `Z0 + X0` the default step does not converge | the first gradient against −sin θ0·sin ε/ε within a derived 6σ, the exact ground energy within derived bounds; the default-step run by a median over 9 seeds | `tests/test_algorithms/test_gradient_options.py` |
| An unknown option raises `ValueError` at the first gradient call; options without a gradient method, or with `spsa_seed`, raise `ValueError` at construction | the stated rule | `tests/test_algorithms/test_gradient_options.py` |
| `"default"` with options: `VQE(gradient=True, gradient_options={"fd_eps": 0.05})` on `QarpEngine` raises naming `"adjoint"`; a mixed adjoint/parameter-shift build names both; a hook engine resolving to finite differences accepts `fd_eps` and names the accepted options for a wrong one | the stated rule and messages | `tests/test_algorithms/test_gradient_options.py` |
| §20's `qarpx` list, parsed from the conventions, equals the test's table, and every name and member exists in the stub and the live module | `src/qarpx/python/qarpx.pyi`, `qarpx` | `tests/test_engines/test_extension_contract.py` |

## Phases

### Phase 1 — Contract text and the default-gradient hook (G1–G3)

- [x] §14 and §20 edits; `extensions.rst`. *(2026-12-22)*
- [x] The hook in the pinned table; the hook and surface-list tests. *(2026-12-22)*

### Phase 2 — `exact_result` (G4)

- [x] `_exact.py`, the export, calling the base's helper; `tests/minimal_engine.py` uses it;
      its tests. *(2026-12-22)*

### Phase 3 — `gradient_options` (G8)

- [x] The eight algorithms (`AdaptVQE` included) and `iterativePCE`'s docstring; their
      tests. *(2026-12-22)*
- [x] `CHANGELOG.md` under *Unreleased*, the hook entry prefixed "Extension contract:".
      *(2026-12-22)*

### Phase 4 — Review fixes

- [x] The hook's result checked; groups per resolved method; `spsa_seed` refused.
      *(2026-12-23)*
- [x] `exact_result`'s qubit check, `Protocol` and stated bound. *(2026-12-23)*
- [x] `gradients.rst`, the extension-engine notebook, §20's noise rule, `extensions.rst`'s
      hook row; the tests above. *(2026-12-23)*
- [x] `to_do.md` entries for what the review found outside this plan. *(2026-12-23)*

## Deviations log

Changes after the green-lit blob `5da9334`, from the review of PR #65, folded into the
sections above:

- G1: the hook must return a concrete method (`"default"` or an unknown name is a
  `CapabilityError`), and may return a different method per primitive;
  `compute_gradients` differentiates each method's primitives as one group with that
  method's options, replacing a bare assert.
- G3: §20 gains the rule on the `noise_model` attribute that §14 points to.
- G4: `exact_result` raises `ValueError` outside `n_qubits`, types `simulator` with a
  `Protocol`, and states the pruning bound as `2**n_qubits * 1e-12`.
- G8: `spsa_seed` is refused; `gradients.rst` and the extension-engine notebook document
  and show the hook and `gradient_options`; the algorithm docstrings name the method the
  options are for.
- Scope: `docs/source/gradients.rst` and `examples/engines/mwe_extension_engine.ipynb`
  added; `to_do.md` gains the review's out-of-scope findings.
- Test plan: rows for the hook's refusals and per-primitive methods, `exact_result`'s
  qubit check, `spsa_seed`, the three `"default"` rejection messages, and §20 parsed
  from the conventions; the finite-difference VQE row checks the step it used.
- Phase 4 added for these fixes.
