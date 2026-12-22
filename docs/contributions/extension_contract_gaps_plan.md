# Close five extension-contract gaps a first external engine found

**Status:** Planned
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-22
**Tier:** Structural
**Branch:** improvement/extension-contract-gaps
**Green-lit:**
**Scope:**
- `src/qarp/engines/_engine.py` (`_default_gradient_method` documented as a hook),
  `src/qarp/engines/__init__.py` and `src/qarp/engines/_exact.py` (new: the public
  `exact_result`).
- `src/qarp/algorithms/_composite/vqa.py`, `vqe.py`, `qaoa.py`, `ssvqe.py`, `vqd.py`,
  `adapt_vqe.py`, `adapt_vqd.py`, `pce.py` (`gradient_options`), `src/qarp/engines/_gradients.py`
  (`gradient_options_for`, the shared check).
- `docs/contracts/qarp_conventions.md` (§14 noise handle; §20 surface list and hook table),
  `docs/source/extensions.rst` (the new hook and helper), `CHANGELOG.md`.
- Tests: `tests/test_engines/test_extension_contract.py`, `tests/minimal_engine.py`
  (the reference consumer serves EXACT through `exact_result`),
  `tests/test_engines/test_exact_result.py` (new),
  `tests/test_algorithms/test_gradient_options.py` (new).
- Records: `docs/contributions/extension_contract_gaps_plan.md` (this file),
  `docs/contributions/README.md` (index row), `docs/contributions/to_do.md` (an
  inconsistency in how the simulator treats an unrecorded `Measure`, found by the
  `exact_result` tests).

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
  true value is −0.39 came out near 400.

Three more gaps that engine hit are already recorded in `to_do.md` (*check_engine on a
noisy engine checks no value*, *A noiseless sampling-only engine*, *Rebuilding a simulator
result with no cbits*); they are not in this plan.

## Design

- **G1: a documented hook.**  `_default_gradient_method(prim) -> str` joins §20's hook
  table as "optional; default: adjoint when declared, amplitudes are provided and the
  primitive is eligible, else parameter shift".  `resolve_method` already calls it and
  checks the result against `gradient_methods`, so an override that returns an undeclared
  method still raises `CapabilityError`.  The `gradient_methods` row drops "which must then
  be declared" in favour of "the hook's result must be declared".  The signature joins
  the pinned table of `test_extension_contract.py`.  No behaviour changes for in-tree
  engines.
- **G2: the surface list.**  §20's `qarpx` bullet adds `Architecture` (constructor,
  `n_qubits`, `edges`), `RoutingOptions`, `RoutingResult`, `qx.CompiledCircuit` (`commands`,
  `initial_logical_to_physical`, `final_logical_to_physical`; distinct from
  `qarp.engines.CompiledCircuit`), the `Device` constructor and members (`n_qubits`,
  `architecture`, `noise_model`, `gate_set`, `directedness`, `check_fits`),
  `Transpiler.transpile` / `transpile_and_optimize`, and `PauliChannelTable.two_qubit`, `+`
  and `len`.  Every name is checked against the stub; no code changes.
- **G3: §14 wording.**  The sentence becomes: in-tree engines copy their `qx.NoiseModel` at
  construction and expose the live one as `engine.noise_model`; the base's noiseless guard
  reads that attribute when present.  An engine whose noise is not a `qx.NoiseModel` names
  its own model differently (§20).
- **G4: `qarp.engines.exact_result`.**  A public function in a new module `_exact.py`,
  exported from `qarp.engines`:
  `exact_result(commands, n_qubits, *, simulator=None, initial_state=None) -> ExactResult`.
  It raises its own `CapabilityError`, naming the offending command found by the shared
  `_find_true_mcm`, on a true mid-circuit operation, strips terminal Measure and Barrier, and returns the Born
  distribution pruned below 1e-12, as the base does.  `simulator` defaults to a fresh
  `qx.QarpSimulator()`.  It calls the base's private `_exact_result` after the check, so
  the public helper and `n_shots=EXACT` cannot drift.  §20's surface list gains it through `__all__`.
- **G8: `gradient_options`.**  `VQA`, `VQE`, `QAOA`, `SSVQE`, `VQD`, `AdaptVQE` (which
  forwards it to its inner VQE), `AdaptVQD`, `PCE` and `cPCE` take `gradient_options: Optional[Mapping[str, Any]] = None` and pass it as `options=`
  to every `run_gradient` call.  `run_gradient` checks the option names at the first
  gradient call; for `"default"` it checks them against the method `"default"` resolves
  to.  `gradient_options` without a gradient method is a `ValueError` at construction.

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
| An override that returns an undeclared method raises `CapabilityError` | the stated rule | `tests/test_engines/test_extension_contract.py` |
| `QarpEngine`'s `"default"` is unchanged (adjoint on a statevector primitive, parameter shift on a sampled one) | the stated rule | `tests/test_engines/test_extension_contract.py` |
| `exact_result` on a circuit with terminal measures, unrecorded measures and barriers | numpy statevector of the unitary prefix, \|ψ\|² | `tests/test_engines/test_exact_result.py` |
| `exact_result` raises `CapabilityError` on a gate after a recorded Measure, a Reset and a branch | the stated rule | `tests/test_engines/test_exact_result.py` |
| `exact_result` with `initial_state` | numpy | `tests/test_engines/test_exact_result.py` |
| `QarpEngine` at `n_shots=EXACT` gives the same result as before (it calls the shared code) | numpy statevector | `tests/test_engines/test_exact_result.py` |
| `VQE(gradient="finite-diff", gradient_options={"fd_eps": 0.05})` passes the step to `run_gradient` | a spy on `run_gradient` receives `options={"fd_eps": 0.05}` | `tests/test_algorithms/test_gradient_options.py` |
| Each of `QAOA`, `SSVQE`, `VQD`, `AdaptVQD`, `PCE` forwards `gradient_options` | the same spy | `tests/test_algorithms/test_gradient_options.py` |
| A finite-difference VQE on a sampling engine at `fd_eps = 0.05` reaches the ground energy of `Z0` | exact −1, within a shot-noise bound | `tests/test_algorithms/test_gradient_options.py` |
| An unknown option raises `ValueError` at the first gradient call; options without a gradient method raise `ValueError` at construction | the stated rule | `tests/test_algorithms/test_gradient_options.py` |
| Every name added to §20's `qarpx` list exists in the stub | `src/qarpx/python/qarpx.pyi` | `tests/test_engines/test_extension_contract.py` |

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
- [x] `CHANGELOG.md` under *Unreleased*, the hook entry prefixed "Extension contract:". *(2026-12-22)*

## Deviations log

- (empty — deviations from the green-lit plan are declared in the PR's
  "Deviations from plan" section and folded back here before merge; silent
  drift is the violation)
