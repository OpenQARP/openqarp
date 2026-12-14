# Add `qarp.toolkits`, one layer for domain toolkits that core never imports

**Status:** Planned
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-10
**Tier:** Structural
**Branch:** feature/toolkits-layer
**Green-lit:**
**Scope:** measured at `develop` `3dbf601`.
- `src/qarp/toolkits/__init__.py` (new)
- `src/qarp/__init__.py` (`toolkits` in the docstring and in `__all__`)
- `docs/contracts/qarp_conventions.md` (§15 one new clause, *at a glance* one row)
- `tests/test_conventions_toolkits.py` (new)
- `tests/test_docs/test_docs_code_blocks.py` (the import-resolution gate reads nested
  pages: `glob` → `rglob` at `:93`)
- `docs/api/qarp.toolkits.rst` (new)
- `docs/source/toolkits.rst` (new), `docs/index.rst` (toctree entry)
- `CHANGELOG.md` (*Unreleased*, *Added*)
- `docs/contributions/toolkits_layer_plan.md` (new), `docs/contributions/README.md`
  (index row)

---

## Why

Two open plans add domain code, and each puts it in a different place:

- `gsp_des_linear_plan.md` (#54, head `bef295c`) puts a differential-equation toolkit
  in `qarp.operators.differential_equations`, a public module beside a private
  package `qarp/operators/_differential_equations/`. The code returns NumPy arrays and
  its own `FunctionOperator`. The other `qarp.operators` namespaces serve chemistry
  (`models`, `integrals`, `ucc`, `onv`) or interop (`functions`, `compat`, `pyscf`),
  as the package docstring says (`src/qarp/operators/__init__.py:1-8`).
- `optimization_problems_plan.md` (#47, head `86dc428`) adds a top-level
  `qarp.problems` for a declarative QUBO builder.

The maintainers plan further domains, quantum machine learning first. One top-level
package per domain puts domain code beside infrastructure (`engines`, `devices`,
`emit`) and adds one top-level name each time. Placement under `operators` or
`algorithms` misdescribes the code: an encoding or a dataset is neither an operator
nor an algorithm.

The paths of #54 and #47 are unreleased. Once released, moving them is a breaking
change, which on `0.x` needs a minor release and a *Changed* entry
(`RELEASING.md:38-41`).

## Design

**Terms.** *Core* is every part of `qarp` except `qarp.toolkits`: its packages, and
the root modules (`__init__`, `errors`, `endianness`). A *toolkit* is
one package `qarp.toolkits.<name>`.

**What a toolkit is.** A toolkit is the classical side of one application domain. It
states a problem in that domain's terms, turns it into the objects core takes
(operators, matrices, vectors, blocks built from core block classes), and reads
results back. Whether code belongs in a toolkit is decided by that description. The
dependency rule below is a constraint every toolkit obeys, not the test for
membership: `qarp.utils` and `qarp.devices` have no importer elsewhere in `src/qarp/`
and are core.

**Imports run one way.**

- Nothing in core imports a toolkit or `qarp.toolkits`, whether at module scope,
  inside a function, under `TYPE_CHECKING`, or as a string passed to
  `importlib.import_module`, `__import__` or `lazy_exports`. A module name computed
  at run time, such as an f-string, is outside what a check can see.
- A toolkit never imports another toolkit. Code two toolkits need moves to core.
- A toolkit reaches core through public paths only: every module component is
  public, and every imported name is in the target's `__all__` (§15 *A package's
  public surface is its `__all__`*). A name gated on an optional extra counts as
  well, because it is in `__all__` only when the extra is installed: it is a key of the
  package's lazy exports or is appended inside a `find_spec` guard. The check must
  give the same answer with or without the extra. Some public modules have no
  `__all__` (`qarp.errors` and `operators.models`, `integrals`, `ucc`, `onv`,
  `pyscf`). For those, a
  non-underscored name counts only if the module defines it itself; a name it
  re-imports does not. So `from qarp.operators.models import FermionOperator` is a
  second path and fails. The one exception is `qarp._lazy`, the
  deferred-export helper a package needs for a name gated on an optional extra (§15
  *Optional dependencies gate the export*). A toolkit that uses it cannot leave the
  tree as an extension without replacing it.
- A toolkit does not import `qarpx`. It sees the compiled backend through `qarp` only:
  `qarp.blocks.AnyBlock` is the type of any block. Circuits therefore come from
  `qarp.blocks` alone, and toolkits stay off the backend surface that the 1.0 item
  folds into one import name (`docs/contributions/README.md`, *Roadmap*).

Code that core imports is core. `qarp.graphs` is core for that reason: `qaoa.py:6`
and `pce.py:8` import it, and `hypergraph_state_block.py:48` imports it lazily. The
chemistry namespaces of `qarp.operators` are core for the same reason:
`ucc_block.py:7-8` and `mapped_onv_state_block.py:6` import them. If core comes to
need toolkit code, that code moves down into core in a minor release, with a
*Changed* entry.

**The inversion.** Core never learns a toolkit type, so a toolkit calls core and not
the other way round:

- **Blocks.** A toolkit defines no block class. It may provide functions that build
  and return instances of core block classes from its own objects:

  ```python
  # qarp/toolkits/differential_equations/_blocks.py
  from qarp.blocks import BlockEncodingBlock, SynthesizedStateBlock

  def derivative_block(encoding, order=1, *, target_qubits=None):
      D = encoding.derivative(order)
      return BlockEncodingBlock(D.matrix, target_qubits=target_qubits, name=f"D{order}")

  def evaluation_state_block(encoding, x, *, order=0):
      row = encoding.evaluation(x, order=order).matrix[0]
      return SynthesizedStateBlock(encoding.n_qubits, row.conj())
  ```

  The result is an ordinary core block: engines, plotting, `ControlledBlock` and the
  §17 symbol contract apply unchanged, and no registry entry is needed. A builder
  whose logic is not specific to the domain moves to `qarp.blocks` or
  `qarp.factories`.
- **Algorithms.** A toolkit defines no algorithm class. It may call the primitive and
  composite algorithms of `qarp.algorithms`.
- **Core types only.** A block or algorithm class in core takes core types: arrays,
  operators, blocks, or a `typing.Protocol` declared in core. Such a Protocol is
  stated in core types and serves any producer, for example anything with
  `to_cost_hamiltonian() -> QubitOperator`. It never mirrors one toolkit's class: a
  core `FunctionEncoding` Protocol shaped on #54's encodings would be the toolkit's
  type under a core name. An algorithm that should accept a toolkit's problem type
  takes such a Protocol, and the toolkit's class satisfies it. No test can tell a
  Protocol stated in core types from one that mirrors a toolkit, or see a class that
  duck-types a toolkit object, so this rule is enforced in review.
- **Everything else** for the domain lives in the toolkit: discretisation, assembly,
  problem builders, result recovery, diagnostics, losses, dataset generators.

One domain can therefore span three packages. This is already the house pattern:
`UCCBlock` sits in `qarp.blocks` and `ucc` in `qarp.operators`;
`HypergraphStateBlock` sits in `qarp.blocks` and `Hypergraph` in `qarp.graphs`. A
toolkit's narrative page links its pieces.

**What this means for the first tenants.** This PR ships the layer empty. #54
becomes `qarp.toolkits.differential_equations`:

- its five block classes that take an encoding or a `FunctionOperator` become
  builder functions as above;
- `RepeatedProductBlock`, which takes only a block, goes to `qarp.blocks`;
- its tests move from `tests/test_algorithms/` to `tests/test_toolkits/`.

#47 becomes `qarp.toolkits.optimization`. Its listed follow-up, QAOA and PCE
accepting `OptimizationProblem`, takes the Protocol route above. Each plan updates its
own Scope and Design.

**Shape.** `qarp.toolkits` follows the root package's pattern (`src/qarp/__init__.py:1-11`):

- it lists each toolkit as a namespace in `__all__` and names it in its docstring
  (§15 *Public depth is declared per package*);
- it imports none of them.

A toolkit is a package, flat by default, with underscored submodules. Its public
`__all__` is public API like any other: once `extension_contract_plan.md` lands, it falls
under the stable surface that plan defines in its §20. Each toolkit gets:

- `tests/test_toolkits/test_<name>/` for its tests;
- `examples/toolkits/<name>/` for its examples, which the nightly
  `pytest --nbmake examples/` already collects;
- `docs/api/qarp.toolkits.<name>.rst`, required by
  `scripts/ci/check_api_inventory.py:70-72`;
- `docs/source/toolkits/<name>.rst`, linked from `docs/source/toolkits.rst`;
- its own `CODEOWNERS` lines. Until then the fallback `* @mekise` covers it.

The shared test modules `tests/conftest.py` and `tests/strategies.py` do not import a
toolkit at module scope. That would load it in every test session. A subprocess test
checks it.

**Existing machinery covers the export rules unchanged.**

- `tests/test_conventions_exports.py:27-39` and `scripts/ci/check_api_inventory.py:40-49`
  walk nested packages, so `qarp.toolkits` and every toolkit get the `__all__`,
  namespace, gating and one-path checks without edits.
- An empty `__all__: list[str] = []` equals the empty public runtime namespace of a
  package that imports nothing, so it passes them, and `check_api_inventory` then
  asks only for `docs/api/qarp.toolkits.rst`.
- `docs/source/api.rst:6-9` globs `docs/api/*`.
- No entry is needed in `pyproject.toml`: `wheel.packages = ["src/qarp"]` (`:293`)
  and the coverage source `qarp` (`:252`) take every subpackage. CI's mypy run
  (`ci.yml:130`) covers `src/qarp` and `tests/`.

**Nested docs pages.** The code-block import gate
(`tests/test_docs/test_docs_code_blocks.py:93`) globs `docs/source/*.rst`, so a page
under `docs/source/toolkits/` would escape it. The static pass already recurses
(`scripts/ci/check_docs_code.py:327`). The gate changes to `rglob`. Baseline keys are
repository-relative paths (`check_docs_code.py:274-275`), so existing keys do not
change, and `docs/source/` holds no other `.rst` below its top level. The change gets
no test of its own: a test that the gate globs recursively would restate the one
line. The first toolkit's page under `docs/source/toolkits/` exercises it.

**Deliberate convention edit (§15).** One new clause, placed after *Public depth is
declared per package*:

> - **Domain toolkits live in `qarp.toolkits`.** A toolkit is the classical side of one
>   application domain: it states a problem in that domain's terms, turns it into
>   objects core takes and reads results back. In this clause, core is every other
>   part of `qarp`.
>   `qarp.toolkits` declares each toolkit as a namespace and imports none. Core never
>   imports a toolkit, a toolkit never imports another or `qarpx`, and a toolkit
>   reaches core through public paths only (`qarp._lazy` excepted). A toolkit defines
>   no block or algorithm class; it may return core blocks it builds and call core
>   algorithms. `tests/test_conventions_toolkits.py` enforces these rules.

*At a glance* gains the row: "Domain toolkits live in `qarp.toolkits`: core never
imports them, and they import only core's public paths | §15". Which existing
packages count as core, and why, is stated in `docs/source/toolkits.rst`, not in the
clause, so the clause does not name packages that can move.

**Adjacent work.** `extension_contract_plan.md` (`feature/extension-contract`,
Planned) edits the same files in the same places:

- the root docstring list and `__all__` (`testing` sorts next to `toolkits`);
- the *at a glance* table;
- `docs/index.rst`;
- `CHANGELOG.md` *Unreleased*;
- the index of `docs/contributions/README.md`.

Textual conflicts are certain, and whichever PR lands second resolves them. There is
no semantic conflict:

- **What "core never imports it" refers to.** In that plan's §20 the sentence means
  the whole in-tree package, toolkits included. Here core is `qarp` minus
  `qarp.toolkits`, and the clause scopes that definition to itself ("in this
  clause"), so §20 and §15's existing "core code paths" keep their own meaning.
- **Where the code lives.** A toolkit is in-tree and tested with the rest of `qarp`.
  An extension is out-of-tree. A domain package outside the repository is an
  extension.

## API sketch

```python
# src/qarp/toolkits/__init__.py
"""Domain toolkits.  Public depth: one namespace per toolkit, none imported here.

A toolkit is the classical side of one application domain: it states a problem
in that domain's terms, turns it into objects core takes (operators, matrices,
vectors, core blocks) and reads results back.  Core never imports a toolkit,
and toolkits never import each other (conventions §15).
"""

__all__: list[str] = []
```

```python
# src/qarp/__init__.py: docstring namespace list and __all__ gain "toolkits",
# sorted after "resources"; nothing imported.
```

Usage, once a toolkit lands:

```python
from qarp.toolkits import differential_equations as de
```

## Test plan

**How the checks work.** The four import checks are pure functions of a source root
and a package name, and they only parse; none imports the code it checks:

- They parse with `ast`, walking every node, not only module-level statements.
- They resolve relative imports with `importlib.util.resolve_name`. The anchor is the
  package itself for an `__init__.py` and the parent package for a plain module.
- The public-path check reads each target's exports from the target's own source,
  also by parsing:
  - the literal `__all__`;
  - the names appended inside `find_spec` guards;
  - the keys passed to `lazy_exports`;
  - for a module without `__all__`, the top-level `def`, `class` and assignment
    names, which leave out what it imports.

**Why the checks can fail while the layer is empty.** Each import check runs
unchanged on a planted tree in `tmp_path` whose violations are listed by hand. The
planted tree covers these import forms:

- `import a.b.c`;
- `from a import x, y`;
- relative `from . import x`, where the module part is `None`;
- `from ..pkg import x`, both from an `__init__.py` and from a plain module;
- an import inside a function;
- an import under `TYPE_CHECKING`;
- string imports through `import_module`, `__import__` and `lazy_exports`;
- `import qarpx` and `from qarpx import x` in a toolkit;
- for the public-path check, a planted core with:
  - a package that exports one name in its literal `__all__`, one appended in a
    `find_spec` guard and one through `lazy_exports`, all three passing;
  - a module without `__all__` that defines one name, which passes, and re-imports
    another, which fails.

The class check is a predicate. It is tested on classes the test defines.

| Test | Oracle | Location |
|---|---|---|
| No module in core imports `qarp.toolkits` or anything below it, by statement or by string | `ast` walk, `resolve_name` | `tests/test_conventions_toolkits.py` |
| A toolkit imports no other toolkit | same | `tests/test_conventions_toolkits.py` |
| A toolkit's imports into core use public module paths and names in the target's `__all__` (or defined in a module without `__all__`), except `qarp._lazy` | same, plus the targets' parsed exports | `tests/test_conventions_toolkits.py` |
| A toolkit does not import `qarpx` | same | `tests/test_conventions_toolkits.py` |
| Each import check reports exactly the hand-listed violations of the planted tree and nothing for a clean tree | the hand-written expected list | `tests/test_conventions_toolkits.py` |
| No class defined in a toolkit subclasses `qx.Block`, `PrimitiveAlgorithm` or `CompositeAlgorithm`. A submodule whose optional extra is missing is skipped, naming the extra | `inspect` and `issubclass` over the imported toolkit modules | `tests/test_conventions_toolkits.py` |
| The class predicate flags a `SimpleBlock`, a `CompositeBlockBase` and a `CompositeAlgorithm` subclass defined in the test, and passes a plain class | the test's own class definitions | `tests/test_conventions_toolkits.py` |
| Importing `qarp` and every public core package in a fresh interpreter leaves neither `qarp.toolkits` nor any module below it in `sys.modules`; `import qarp.toolkits` loads no toolkit | `sys.modules` in a subprocess | `tests/test_conventions_toolkits.py` |
| Importing `tests.conftest` and `tests.strategies` in a fresh interpreter loads no `qarp.toolkits` module | `sys.modules` in a subprocess | `tests/test_conventions_toolkits.py` |
| `qarp.toolkits` declares `__all__`, its namespaces are declared and justified, its runtime names equal `__all__` | the existing introspection oracles | `tests/test_conventions_exports.py` (unchanged; it walks packages) |
| `docs/api/qarp.toolkits.rst` exists and the docs build | `scripts/ci/check_api_inventory.py`, Sphinx | CI `docs` job |

There is no example notebook. The layer has no behaviour to show, and each toolkit
ships its own under `examples/toolkits/<name>/`.

## Phases

### Phase 1 — The layer, its rule and its tests

- [ ] `src/qarp/toolkits/__init__.py`; `toolkits` in `src/qarp/__init__.py`'s docstring
  and `__all__`.
- [ ] §15 clause and *at a glance* row in `qarp_conventions.md`.
- [ ] `tests/test_conventions_toolkits.py` with the planted tree and the class
  predicate cases.
- [ ] `tests/test_docs/test_docs_code_blocks.py` reads nested pages.
- [ ] `docs/api/qarp.toolkits.rst`; `docs/source/toolkits.rst` and its `docs/index.rst`
  entry. The page states what a toolkit is, where each kind of code goes, which
  packages are core and why, and the builder pattern. It has no runnable code
  blocks.
- [ ] `CHANGELOG.md` *Added*: the `qarp.toolkits` namespace and its import rule.

## Deviations log

- (empty — deviations from the green-lit plan are declared in the PR's
  "Deviations from plan" section and folded back here before merge; silent
  drift is the violation)
