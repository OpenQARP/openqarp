# Add `qarp.toolkits`, one layer for domain toolkits that core never imports

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-10
**Tier:** Structural
**Branch:** feature/toolkits-layer
**Green-lit:** 2026-12-20, plan blob c4e5b94ef1f64786a946d099d4d024e4030b6e85
**Scope:** measured at `develop` `771b3b0`.
- `src/qarp/toolkits/__init__.py` (new)
- `src/qarp/__init__.py` (`toolkits` in the docstring and in `__all__`)
- `docs/contracts/qarp_conventions.md` (§15 one new clause and one path in *Narrative
  docs are gated*, *at a glance* one row)
- `tests/test_conventions_toolkits.py` (new)
- `tests/test_import_time.py` (three rows; `_loaded_after` runs from the repository root)
- `tests/test_docs/test_docs_code_blocks.py`, `tests/test_docs/test_xref_targets.py` (both
  gates read nested pages: `glob` → `rglob` at `:93` and `:21`)
- `scripts/ci/check_docs_code.py` (docstring: the path it names)
- `docs/api/qarp.toolkits.rst` (new)
- `docs/source/toolkits.rst` (new), `docs/index.rst` (toctree entry)
- `docs/source/extensions.rst` (*Domain code* links to the new page)
- `CHANGELOG.md` (*Unreleased*, *Added*)
- `docs/contributions/toolkits_layer_plan.md` (new), `docs/contributions/README.md`
  (index row)
- Added in review (declared in the Deviations log): `tests/test_toolkits/__init__.py`
  (new), `docs/contributions/to_do.md`

---

## Why

Two open plans add domain code, and each puts it in a different place:

- `gsp_des_linear_plan.md` (#54, head `bef295c`) puts a differential-equation toolkit
  in `qarp.operators.differential_equations`, a public module beside a private
  package `qarp/operators/_differential_equations/`. The code returns NumPy arrays and
  its own `FunctionOperator`. The other `qarp.operators` namespaces serve chemistry
  (`models`, `integrals`, `ucc`, `onv`) or interop (`functions`, `compat`, `pyscf`),
  as the package docstring says (`src/qarp/operators/__init__.py:1-8`).
- `optimization_problems_plan.md` (#47, head `c85c3dc`) adds a top-level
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
results back. That description decides where new code goes. The dependency rule below is
a constraint every toolkit obeys, not the test for membership: `qarp.utils` has no
importer elsewhere in `src/qarp/` and is core.

**Toolkit or extension.** A toolkit is maintained by the OpenQARP maintainers and
released with `qarp`. Domain code that someone else maintains, or that needs its own
licence or release cycle, is an extension (§20).

**Existing domain code stays in core.** `qarp.graphs` and the chemistry namespaces of
`qarp.operators` (`models`, `integrals`, `ucc`, `onv`, `pyscf`) fit the description of a
toolkit. They stay where they are: they are released, so a move breaks their paths, and
core builds on most of them (`qaoa.py:6` and `pce.py:8` import `qarp.graphs`,
`ucc_block.py:7-8` imports `onv` and `ucc`). New code that extends one of these
namespaces goes there. A new application, in chemistry or elsewhere, is a toolkit.

**Imports run one way.**

- Nothing in core imports a toolkit or `qarp.toolkits`, whether at module scope,
  inside a function, under `TYPE_CHECKING`, or through a string that names the module.
- A toolkit never imports another toolkit, nor `qarp.toolkits` itself, which would reach
  the others as attributes. Code two toolkits need moves to core.
- A toolkit reaches core through public paths only: every module component is public,
  and every imported name is in the target's `__all__` (§15 *A package's public surface
  is its `__all__`*). A name gated on an optional extra counts as well, because it is in
  `__all__` only when the extra is installed: it is a key of the package's lazy exports
  or is appended inside a `find_spec` guard. The check must give the same answer with or
  without the extra. Some public modules have no `__all__` (`qarp.errors` and
  `operators.models`, `integrals`, `ucc`, `onv`, `pyscf`). For those, a non-underscored
  name counts only if the module defines it itself; a name it re-imports does not. So
  `from qarp.operators.models import FermionOperator` is a second path and fails. The
  one exception is `qarp._lazy`, the deferred-export helper a package needs for a name
  gated on an optional extra (§15 *Optional dependencies gate the export*). A toolkit
  that uses it cannot leave the tree as an extension without replacing it.
- A toolkit does not import `qarpx`. It sees the compiled backend through `qarp` only:
  `qarp.blocks.AnyBlock` is the type of any block, and `QarpBlock` the type where
  Python-only members such as `.symbols` are read (§13). Circuits therefore come from
  `qarp.blocks` alone, and toolkits stay off the backend surface that the 1.0 item
  folds into one import name (`docs/contributions/README.md`, *Roadmap*). No `qarp`
  package exports `Param`, `Command` or `GateType`. A toolkit that needs one of them
  first adds the export to a core package.

**Moving code into core.** Code that core comes to need, or that two toolkits share,
moves to the core package whose subject it fits. The move breaks the toolkit's path. A
helper that is not specific to the domain stays in the toolkit until a second toolkit
needs it. On `0.x` the move takes a minor release with a *Changed* entry. From 1.0 it
takes a minor release in which the old name still works and warns, then a major one
(`RELEASING.md`, *Versioning*). Code known to be shared therefore goes to core before
its first release.

**The inversion.** Core never learns a toolkit type, so a toolkit calls core and not
the other way round:

- **Blocks.** A toolkit defines no block class. It provides functions that build and
  return instances of core block classes from its own objects. A core block holds only
  what its own class stores, so a builder whose caller needs more (a norm, a scale, the
  unpadded dimensions, the wires) returns a small record with the block in it. A sketch,
  in which `_pad` fills with zeros to a power of two of at least 2:

  ```python
  # qarp/toolkits/differential_equations/_blocks.py
  @dataclass(frozen=True)
  class EncodedOperator:
      block: BlockEncodingBlock
      scale: float  # operator = scale * lambda_norm * (block's submatrix at ancillas 0)

  @dataclass(frozen=True)
  class EvaluationState:
      block: SynthesizedStateBlock
      feature_norm: float

  def derivative_block(encoding, order=1, *, target_qubits=None) -> EncodedOperator:
      matrix = _pad(encoding.derivative(order).matrix)
      scale = float(np.abs(matrix).max())
      terms = LinearCombinationUnitaries(matrix / scale, pad=False, tol=0.0).decomposition()
      block = BlockEncodingBlock(
          coefficients=[c for _, c in terms],
          unitaries=[pauli for pauli, _ in terms],
          target_qubits=target_qubits,
          name=f"D{order}",
      )
      return EncodedOperator(block, scale)

  def evaluation_state(encoding, x, *, order=0) -> EvaluationState:
      row = _pad(encoding.evaluation(x, order=order).matrix)[0]
      block = SynthesizedStateBlock(row.size.bit_length() - 1, list(row.conj()))
      return EvaluationState(block, float(np.linalg.norm(row)))
  ```

  The explicit coefficients keep entries that the matrix argument of
  `BlockEncodingBlock` drops below its absolute 1e-12 cutoff. The norm is in the record
  because `SynthesizedStateBlock` normalises its input.

  The block is an ordinary core block: engines, plotting, `ControlledBlock` and the §17
  symbol contract apply unchanged, and no registry entry is needed. A builder whose logic
  is not specific to the domain moves to `qarp.blocks` or `qarp.factories`.
- **Blocks that need a class.** A block needs its own class when it overrides
  `structure()` or `classical_action()` (§13), when it declares a known state of its own
  (`prepares_known_state`), or when it carries a method or state that must follow the
  block's symbol operations. Such a class goes to `qarp.blocks`, even if only one domain
  uses it, and takes core types. Convenience, a nicer name or stored metadata is not a
  reason for a class.
- **Algorithms.** A toolkit defines no algorithm class, meaning no subclass of
  `PrimitiveAlgorithm` or `CompositeAlgorithm`. It may call the primitive and composite
  algorithms of `qarp.algorithms`. A plain class that holds state and calls them, such as
  a classifier with `fit` and `predict`, is allowed.
- **No subclass of any core class.** The two rules above are cases of a general one: no
  class in a toolkit inherits from a class of core or of `qarpx`. This covers the other
  extension points too (`Optimizer`, `Engine`, `Mapping`, `GroupingStrategy`,
  `ShadowKernel`, `BlockFactory`). A new one of those belongs in core or in an extension.
  The exception classes of `qarp.errors` are exempt. A toolkit's class satisfies a core
  Protocol by its structure, without inheriting from it.
- **Core types only.** A block or algorithm class in core takes core types: arrays,
  operators, blocks, callables, or a `typing.Protocol` declared in core. Such a Protocol
  meets two conditions: every type in its signatures is a core, NumPy, SymPy or
  standard-library type, and the core class that takes it uses every member. A core
  `FunctionEncoding` Protocol shaped on #54's encodings fails the first, because its
  methods return the toolkit's `FunctionOperator`. No test sees a core class that
  duck-types a toolkit object, or a toolkit class that reimplements an algorithm without
  inheriting, so this rule and those cases are enforced in review.
- **Everything else** for the domain lives in the toolkit: discretisation, assembly,
  problem builders, result recovery, diagnostics, losses, dataset generators.

One domain can therefore span three packages. This is already the house pattern:
`UCCBlock` sits in `qarp.blocks` and `ucc` in `qarp.operators`;
`HypergraphStateBlock` sits in `qarp.blocks` and `Hypergraph` in `qarp.graphs`. A
toolkit's narrative page links its pieces.

**What this means for the first tenants.** This PR ships the layer empty. #54
becomes `qarp.toolkits.differential_equations`:

- its five block classes that take an encoding or a `FunctionOperator` become builder
  functions as above;
- `RepeatedProductBlock`, which takes a block and a number of copies, goes to
  `qarp.blocks`: its `factor_block()` must follow the symbol operations;
- of its twelve new test files, the one for `RepeatedProductBlock` stays in
  `tests/test_blocks/`. The other eleven, now planned under `tests/test_operators/`,
  `tests/test_blocks/` and `tests/test_algorithms/`, go to
  `tests/test_toolkits/test_differential_equations/`;
- its edit of `tests/strategies.py` keeps only the entry for `RepeatedProductBlock`.

#47 becomes `qarp.toolkits.optimization`. Its listed follow-up is QAOA and PCE accepting
`OptimizationProblem`, and the two differ:

- QAOA already takes a `QubitOperator` (`qaoa.py:21`), so the problem's operator passes
  straight in. If QAOA is to take the problem itself, it does so through a core Protocol
  with the one method `to_cost_hamiltonian() -> QubitOperator`.
- PCE takes a graph and two callables (`pce.py:403-412`), which an operator does not
  supply. The toolkit builds the graph and the two callables from the problem, and
  `pce.py` does not change.

Each plan updates its own Scope and Design.

**Shape.** `qarp.toolkits` follows the root package's pattern (`src/qarp/__init__.py:1-11`):

- it lists each toolkit as a namespace in `__all__` and names it in its docstring
  (§15 *Public depth is declared per package*);
- it imports none of them.

A toolkit is a package, flat by default, with underscored submodules. Its public
`__all__` is public API like any other and part of the stable extension surface (§20).
Toolkits have no provisional status: on `0.x` a minor release may change any public name
(`RELEASING.md`, *Versioning*). Whether they need one is decided before 1.0. Each toolkit
gets:

- `tests/test_toolkits/test_<name>/` for its tests;
- `examples/toolkits/<name>/` for its examples, which the nightly
  `pytest --nbmake examples/` already collects;
- `docs/api/qarp.toolkits.<name>.rst`, required by
  `scripts/ci/check_api_inventory.py:70-72`;
- `docs/source/toolkits/<name>.rst`, linked from `docs/source/toolkits.rst`;
- its own `CODEOWNERS` lines. Until then the fallback `* @mekise` covers it.

An optional dependency of a toolkit is an extra in `pyproject.toml`, gated as §15 asks.
It also joins `full-dev`, which CI's `pytest` job installs, and `full`, which the nightly
notebook job installs (`nightly.yml:77`); an extra kept out of both on purpose, as
`oqtopus` is, is named by those jobs instead. Otherwise the toolkit's tests are skipped
and its example fails. A change to `full-dev` moves the coverage number (§15).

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
- The empty layer needs no entry in `pyproject.toml`: `wheel.packages = ["src/qarp"]`
  (`:299`) and the coverage source `qarp` (`:258`) take every subpackage. CI's mypy run
  (`ci.yml:132`) covers `src/qarp` and `tests/`.

**Nested docs pages.** Two gates glob `docs/source/*.rst`, so a page under
`docs/source/toolkits/` would escape both: the code-block import gate
(`tests/test_docs/test_docs_code_blocks.py:93`) and the cross-reference gate
(`tests/test_docs/test_xref_targets.py:21`). Both change to `rglob`. The static pass
already recurses (`scripts/ci/check_docs_code.py:327`). Baseline keys are
repository-relative paths (`check_docs_code.py:274-275`), so existing keys do not
change, and `docs/source/` holds no other `.rst` below its top level. The change gets
no test of its own: a test that a gate globs recursively would restate the one line. The
first toolkit's page under `docs/source/toolkits/` exercises it.

**Deliberate convention edits (§15).** One new clause, placed after *Public depth is
declared per package*:

> - **Domain toolkits live in `qarp.toolkits`.** A toolkit is the classical side of one
>   application domain, maintained and released with `qarp`: it states a problem in that
>   domain's terms, turns it into objects core takes and reads results back. In this
>   clause, core is every other part of `qarp`.
>   `qarp.toolkits` declares each toolkit as a namespace and imports none. Core never
>   imports a toolkit, a toolkit never imports another, `qarp.toolkits` itself or
>   `qarpx`, and a toolkit reaches core through public paths only (`qarp._lazy`
>   excepted). No toolkit class inherits from a core class (`qarp.errors` excepted), so a
>   toolkit defines no block or algorithm class; it may return core blocks it builds and
>   call core algorithms. `tests/test_conventions_toolkits.py` enforces this paragraph,
>   with `tests/test_import_time.py` at run time and `tests/test_conventions_exports.py`
>   for the declarations.
>
>   A block that needs its own class goes to `qarp.blocks`. A core class never takes a
>   toolkit's type: it takes core types (arrays, operators, blocks, callables), or a
>   Protocol declared in core whose signatures use only core, NumPy, SymPy and
>   standard-library types and whose every member it uses. The reviewer enforces this
>   paragraph.

*Narrative docs are gated* names `docs/source/**/*.rst` in place of `docs/source/*.rst`,
as do the docstrings of `check_docs_code.py` and `test_docs_code_blocks.py`.

*At a glance* gains the row: "Domain toolkits live in `qarp.toolkits`: core never
imports them, and they reach core through its public paths only | §15". Which existing
packages count as core, and why, is stated in `docs/source/toolkits.rst`, not in the
clause, so the clause does not name packages that can move.

**The extension contract (§20).** §20 already names this layer: nothing in the
repository imports an extension, "no `qarp` package, `qarp.toolkits` included", and
an extension's model lives "never in `qarp` or a toolkit". The two rules fit:

- **What "core" refers to.** §20 speaks of the whole in-tree package, toolkits
  included. Here core is `qarp` minus `qarp.toolkits`, and the clause scopes that
  definition to itself ("in this clause"), so §15's existing "core code paths" keeps its
  own meaning.
- **Where the code lives.** A toolkit is in-tree and tested with the rest of `qarp`.
  A domain package outside the repository is an extension, which §20 allows to add
  domain code. A toolkit that leaves the tree changes its import path, a breaking
  change listed under *Changed* (§20).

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
# sorted after "testing"; nothing imported.
```

Usage, once a toolkit lands:

```python
from qarp.toolkits import differential_equations as de
```

## Test plan

**How the checks work.** The import and class checks are pure functions of a source
root, and they only parse; none imports the code it checks. They give the same answer
with or without an optional extra.

- They parse with `ast`, walking every node, not only module-level statements.
- They resolve relative names with `importlib.util.resolve_name`. The anchor is the
  package itself for an `__init__.py` and the parent package for a plain module.
- A string counts as an import when the whole string is a dotted module path, absolute
  (`"qarp.toolkits.x"`) or relative (`"..toolkits.x"`). The function that receives it
  does not matter, so an aliased `import_module`, a keyword argument, a constant defined
  elsewhere and the `_lazy_exports` alias that every package uses are all covered. Prose
  that mentions a path is not a match.
- In core and in a toolkit, reading an attribute named `toolkits` is a violation, and so
  is `from qarp import *`.
- The layer check reads `qarp/toolkits/__init__.py`, which may import nothing, by a
  statement or by a string that names a module, and reports a module directly under
  `qarp/toolkits/`: a toolkit is a package, and shared code goes to core.
- The public-path check covers import statements, names of core used as attributes
  (`models.FermionOperator`, `blocks._block`), and strings that name a private module of
  core. It reads each target's exports from the target's own source, also by parsing:
  - the literal `__all__`;
  - the names added by `__all__ += [...]` inside `find_spec` guards;
  - the keys passed to `lazy_exports`, under its own name or an alias;
  - for a module without `__all__`, the top-level `def`, `class` and assignment
    names, which leave out what it imports.

  An `__all__` written in any other form is an error, not an empty list. A toolkit's own
  `lazy_exports` mapping is read as well: each entry is `from <submodule> import <name>`
  run on first use, resolved against the package the call names, and is held to the same
  rule. An entry whose package or submodule is not literal is an error.
- The class check takes every `class` statement, nested ones and those inside functions
  included. It resolves each base through the module's imports, assignments of an
  imported name, and the toolkit's own re-imports. A name keeps every path it is bound
  to anywhere in the module, so a later or nested binding hides none. A base that can
  resolve to core or `qarpx`, other than `qarp.errors`, is a violation. The walk ends on
  the depth of a path, which a name assigned from its own attribute would grow without
  end.

**What the checks cannot see.** A module name computed at run time (an f-string,
`getattr`, a `pkgutil` walk, `exec`), `__import__` with a `fromlist`, an entry point, a
base that is an expression or comes from a star import, an alias of an alias that is
first set in a nested block, a name bound by unpacking, a walrus or a loop target, a
`metaclass=`, an attribute read on the result of a call, and a class built by a call
(`type(...)`, `types.new_class`). The clause covers these too, and the reviewer looks
for them.

**What the checks report without cause.** They do not tell the scopes of a module
apart, so a parameter that has the name of an imported core object can be reported, and
so can a name bound to a core object in one place and to the toolkit's own in another. A
string that is exactly a module path counts wherever it stands: `"..data"` in a toolkit
reads as `qarp.toolkits.data`, `"qarpx"` as the backend. An attribute named `toolkits`
on any object counts as the layer. Renaming clears each report.

**Why the checks can fail while the layer is empty.** Each check runs unchanged on a
planted tree in `tmp_path` whose violations are listed by hand. The planted tree covers,
among others:

- `import a.b.c`;
- `from a import x, y` and `from qarp import *`;
- relative `from . import x`, where the module part is `None`;
- `from ..pkg import x`, both from an `__init__.py` and from a plain module;
- an import inside a function;
- an import under `TYPE_CHECKING`;
- string imports: a literal argument, an aliased `import_module`, `name=`, a relative
  name with `package=`, a constant defined elsewhere, and an aliased `lazy_exports`;
- attribute access, `import qarp as q` then `q.toolkits`;
- in the layer, an import in its `__init__.py` by a statement, `__import__`, a string or
  a lazy export, a module that is not a package and a directory without an
  `__init__.py`;
- in a toolkit, `from qarp import toolkits`, `from .. import other`,
  `from ..other import x`, `import qarpx` and `from qarpx import x`;
- for the public-path check, a planted core with:
  - a package that exports one name in its literal `__all__`, one appended in a
    `find_spec` guard and one through an aliased `lazy_exports`, all three passing;
  - a module without `__all__` that defines one name, which passes, and re-imports
    another, which fails;
  - a private module reached by an attribute and by a string, an undeclared name
    reached by an attribute, a name the package defines and leaves out of `__all__`, and
    a toolkit's lazy export of a re-imported or undeclared name, which fail;
  - a package whose `__all__` the parser cannot read, which is an error;
- for the class check, a base imported by name, under an alias, as a module attribute,
  through an assignment and through a re-import, in a module-level class, a nested class
  and a class inside a function, and a base whose name is bound again later or in a
  function. A plain class, a class on the toolkit's own base, a `typing.Protocol` and a
  subclass of a `qarp.errors` exception pass.

One row below cannot fail while the layer is empty: "`import qarp.toolkits` loads no
toolkit" starts to test something with the first toolkit.

| Test | Oracle | Location |
|---|---|---|
| No module in core refers to `qarp.toolkits` or anything below it, by statement, string or attribute | `ast` walk, `resolve_name` | `tests/test_conventions_toolkits.py` |
| A toolkit refers to no other toolkit and not to `qarp.toolkits` itself | same | `tests/test_conventions_toolkits.py` |
| A toolkit's imports into core use public module paths and names in the target's `__all__` (or defined in a module without `__all__`), except `qarp._lazy`, and it names no private part of core | same, plus the targets' parsed exports | `tests/test_conventions_toolkits.py` |
| The layer's `__init__.py` imports nothing, and the layer holds packages only | same | `tests/test_conventions_toolkits.py` |
| A toolkit does not import `qarpx` | same | `tests/test_conventions_toolkits.py` |
| No class in a toolkit inherits from a class of core or `qarpx`, except from `qarp.errors` | `ast` walk, bases resolved through imports, assignments and re-imports | `tests/test_conventions_toolkits.py` |
| Each check reports exactly the hand-listed violations of the planted tree and nothing for a clean tree | the hand-written expected list | `tests/test_conventions_toolkits.py` |
| The parsed exports of every public core module that has an `__all__` equal its runtime `__all__`, plus the lazy names whose extra is missing | the imported modules | `tests/test_conventions_toolkits.py` |
| Importing `qarp` and every public core package in a fresh interpreter does not load `qarp.toolkits` | `sys.modules` in a subprocess, `_loaded_after` | `tests/test_import_time.py` |
| `import qarp.toolkits` loads none of the toolkits in its `__all__` | same | `tests/test_import_time.py` |
| Importing `tests.conftest` and `tests.strategies` in a fresh interpreter, from the repository root, does not load `qarp.toolkits` | same | `tests/test_import_time.py` |
| `qarp.toolkits` declares `__all__`, its namespaces are declared and justified, its runtime names equal `__all__` | the existing introspection oracles | `tests/test_conventions_exports.py` (unchanged; it walks packages) |
| `docs/api/qarp.toolkits.rst` exists and the docs build | `scripts/ci/check_api_inventory.py`, Sphinx | CI `docs` job |

There is no example notebook, which departs from §15 (*`examples/` is executed CI
surface*: a structural feature ships an example). The layer has no behaviour to show, and
each toolkit ships its own under `examples/toolkits/<name>/`.

## Phases

### Phase 1 — The layer, its rule and its tests

- [x] `src/qarp/toolkits/__init__.py`; `toolkits` in `src/qarp/__init__.py`'s docstring
  and `__all__`. *(2026-12-16)*
- [x] §15 clause, the path in *Narrative docs are gated* and the *at a glance* row in
  `qarp_conventions.md`. *(2026-12-16)*
- [x] `tests/test_conventions_toolkits.py` with the planted tree. *(2026-12-16)*
- [x] The three rows in `tests/test_import_time.py`. *(2026-12-16)*
- [x] `tests/test_docs/test_docs_code_blocks.py` and `tests/test_docs/test_xref_targets.py`
  read nested pages; the docstrings name the nested path. *(2026-12-16)*
- [x] `docs/api/qarp.toolkits.rst`; `docs/source/toolkits.rst` and its `docs/index.rst`
  entry. The page states what a toolkit is and how it differs from an extension, where
  each kind of code goes, which packages are core and why, and the builder pattern. It
  has no runnable code blocks. *Domain code* in `docs/source/extensions.rst` links to it. *(2026-12-16)*
- [x] `CHANGELOG.md` *Added*: the `qarp.toolkits` namespace and its import rule. *(2026-12-16)*

## Deviations log

- Review: `tests/test_toolkits/__init__.py` (outside the green-lit Scope, now added to
  it) makes the toolkits' test directory a package like every other, so two toolkits may
  each have a `test_api.py`; the guide asks each `test_<name>/` for its own.
- Review: three violations passed the checks and are now reported: a core base whose
  name is bound again later or in a function, a reference in the layer's `__init__.py`
  made by a string or `__import__`, and a toolkit's lazy export of a core name that is
  re-imported or undeclared, resolved against the package the call names.  A package now
  shadows a module of its name, a name defined under a module-level `if`, `try` or
  `with` counts as defined, `lazy_exports` called as an attribute of `qarp._lazy` is
  read, a toolkit's lazy export that is not literal is an error, a file that does not
  parse is named, the class walk is bounded by path depth and takes its candidates in
  sorted order, and bindings and export lists are read once per module (the class check
  was quadratic).
- Review: the §15 clause names `qarp.toolkits` itself among what a toolkit never imports,
  and the two other test files that enforce its first paragraph; the *at a glance* row
  says "reach core through its public paths only", since a toolkit imports NumPy too.
- Review: the guide separates a classical helper, which stays in the toolkit until a
  second one needs it, from a function that builds a block from core types only, which
  goes to core from the start; it points an optional name to the §15 gating clause,
  says where the toolkits' `toctree` goes, lists what only the reviewer checks, and
  states what the checks report without cause.
- Review: facts measured again at `develop` `771b3b0`: `qarp.devices` has an importer
  (`OqtopusEngine`), CI's jobs name the `oqtopus` extra beside `full-dev` and `full`,
  and four line references moved.
- Review: `docs/contributions/to_do.md` (outside the green-lit Scope, now added to it)
  gains an entry on the unanchored `.gitignore` patterns, which would swallow a toolkit
  named `env` or `build`.
