# Review of #47 plan: Declarative optimization-problem builder for QAOA/PCE

Gate 1 review of `optimization_problems_plan.md` at `86dc428` (plan blob `c99e81b`),
checked against the code at `develop` `3dbf601`. No implementation exists yet, so this
checks the plan's claims against the code and its design against what it will meet.
Findings only; the green-light is the reviewer's call. `plan:N` is a line of the plan at
`86dc428`.

It is also read against `toolkits_layer_plan.md` of Draft PR #58 (branch
`feature/toolkits-layer` at `cf8b2fb`, plan blob `5f75c21`), which is Planned and not
green-lit. `toolkits:N` is a line of that plan. B6 depends on it.

Every number below comes from one 3-variable instance, compiled by hand and run on
`develop`: minimise `3 x0 − 2 x1 + x2 + 4 x0 x1 − x1 x2 + 1.5` subject to
`x0 + x1 + x2 == 1` with penalty 10. Its optimum is `x = (0, 1, 0)` at −0.5. With
`x = (1 − Z)/2` the operator has constant 13.25 and linear terms −7.5, −4.75, −5.25.

## Summary

The core of the design is sound. Compiling the instance by hand with `x_i = (1 − Z_i)/2`,
qubit `i` for variable `i`, gives an operator whose diagonal equals objective plus penalty
on all eight states with qubit 0 as the least significant bit, and fails with the opposite
bit order. `QAOA` accepts that operator, keeps its linear terms and its constant. Every
file and line reference in the plan still resolves on `develop`. What needs work before a
green-light:

- **B1.** `PCE` cannot consume the builder's output: it takes a graph only and reads
  neither linear terms nor the constant.
- **B2.** The binary-to-spin map the plan says it reuses does not exist; it is new code and
  the plan has to state it.
- **B3.** No row of the test plan checks the compiled operator against an independent
  reference that can see a sign or direction error.
- **B4.** The constant is lost on every path through a graph, and one planned test fails
  because of it.
- **B5.** The scope list misses four files and names one that needs no edit.
- **B6.** The package is a domain toolkit: the toolkits plan places it at
  `qarp.toolkits.optimization`, not at a top-level `qarp.problems`.

B1 and B6 decide the shape of the plan, so settle Q1 and the order of B6 first. B2 and B4
are statements the plan has to add; the design they describe is the one the author
evidently intends. B3 is one added row.

Should fix: S1–S11. Nits: N1–N7. Five questions for the humans close the review.
S9–S11 are about the module layout and come from reading the API sketch against
`qarp.graphs`; nothing was run for them.

## Blockers

### B1. `PCE` cannot consume the output

plan:31-34 says `QAOA` and `PCE` each take a `Graph` or a `QubitOperator`, and plan:44-46
that both "gain one more producer of the inputs they already accept". `QAOA` does
(`qaoa.py:21`). `PCE` takes `graph: Graph` only (`pce.py:403-406`).

Its default functions do not read what the builder would emit. `to_graph()` delegates to
`qubit_operator_to_graph` (plan:69-70), which stores a linear term in the `linear` node
attribute and drops the constant (`_utils.py:64-67`, `:88-89`).
`classical_function_max_cut` (`pce.py:50-70`) sums the weights of cut edges and reads no
node attribute; `quantum_function_max_cut` (`pce.py:88-91`) likewise. An equality penalty
always produces linear terms and a constant, so every constrained problem loses part of
itself on the way into `PCE`.

On the instance, the classical function returns the same eight values with and without
the `linear` attributes. Its largest value, 11.0, is shared by `(0, 1, 1)` and
`(1, 0, 0)`, and its smallest, 0.0, by `(0, 0, 0)` and `(1, 1, 1)`; the optimum is
`(0, 1, 0)`. `PCE` would solve a different problem and raise nothing. plan:213 tests this
hand-off as a type-compatibility check in a nightly notebook, which passes.

The two consumers also disagree on how a graph carries a linear term. `PCE`'s default
function reads a self-loop as one (`pce.py:67-68`), which is the idiom plan:36-40 cites.
`graph_to_cost_hamiltonian` rejects a self-loop with `ValueError` (`_utils.py:37-38`,
`:53-58`), and so does `QAOA` given such a graph. No single graph means the same problem
to both.

Either give `PCE` a real path or take it out of this plan: title, Why, the example
(plan:115-120) and row plan:213. Under the toolkit rules of B6 two paths exist, and Q1
asks which:

- a classical and quantum function pair built from the problem, which the user passes to
  `PCE` (plan:144-145 already names `to_pce_functions()` for another purpose). They are
  plain callables, so `pce.py` does not change;
- `PCE` accepting a Protocol declared in core. That changes `pce.py` and is the follow-up
  of plan:129-134.

### B2. The binary-to-spin map is new code; state it

plan:65-68 says `to_cost_hamiltonian()` uses "the same `Z_i = 1 − 2x_i` substitution
already codified in `graph_to_cost_hamiltonian`". That function has no substitution. It
maps Ising weights to an Ising operator, `Σ w Z_i Z_j + Σ c Z_i`, with no constant
(`_utils.py:13-50`; its docstring says it is "QAOA's Ising form, not the MaxCut
objective"). `qarp_conventions.md` has no entry for a binary or QUBO form either.

So the map is written in `qarp.problems`, and plan:71-72 ("never builds a conversion of its
own that the `graphs` package doesn't already own") cannot hold. State in the Design:

- `x_i = (1 − Z_i)/2`, so `x_i = 1` is `|1⟩` on qubit `i`;
- qubit `i` is variable `i`, least significant bit first (§1);
- the constant is kept as the identity term of the operator.

Blocker because two implementers would pick different signs, and the test plan as written
cannot tell them apart (B3).

### B3. No independent check of the compiled operator

The operator is diagonal, so comparing its diagonal with the objective plus penalty on
all `2^n` states checks it completely. No row does that:

- plan:208 compares `to_cost_hamiltonian()` with `graph_to_cost_hamiltonian` on "the
  equivalent hand-built `Graph`". That graph needs Ising weights, which only the hand
  expansion of B2 provides, so the real oracle is that expansion and the row should name
  it, with its constant.
- plan:209 compares an operator with itself after a round trip, and fails when the
  operator has a constant (B4).
- plan:210 is a round trip, as the row says.
- plan:211 enumerates all assignments but is worded to stay "independent of the
  compiled-Hamiltonian path", so it tests `evaluate` and `is_feasible` only.
- plan:212, Lucas number partitioning, is the one independent oracle on the operator, and
  it cannot see the errors most likely here. The objective is zero and the penalty
  `(Σ n_i x_i − S/2)²` is unchanged under `x → 1 − x`, so a wrong spin sign passes, and so
  does minimise swapped with maximise. Checked on `n = [3, 1, 1, 2, 2, 1]`: the penalty is
  symmetric on all 64 states, equals `(1/4)(Σ n_i s_i)²`, and has ten optima at 0.

Add a row: for a named instance with linear terms, a constant and one constraint,
`diag(H)[b] == f(x) + Σ P (g·x − r)²` for every `b`, with `x_i` bit `i` of `b`, and `f`
and `g` written by hand in the test, not evaluated through `Expression`. On the instance
above this row separates the two bit orders and the two spin signs. Then the reviewer can
sign "every oracle is independent"; today that sentence is not true of the rows that
matter.

### B4. The constant is lost on every path through a graph

`qubit_operator_to_graph` drops the constant: it "has no home on a graph"
(`_utils.py:66-67`). Three consequences:

- plan:209, `from_qubit_operator(h).to_cost_hamiltonian() == h`, fails for any `h` with a
  constant if the lift goes through `qubit_operator_to_graph` as plan:106 says. The
  builder's own output always has one (13.25 on the instance). The round trip returns the
  operator minus exactly that constant.
- `to_graph()` returns a problem shifted by the constant. Given the operator, `QAOA`
  keeps 13.25 in its energy; given the graph, it reports energies without it, so they
  differ from `evaluate()` plus penalty by a fixed offset.
- `from_graph` on a MaxCut graph gives a problem whose `evaluate()` is the Ising value
  `Σ w − 2·cut`, not the cut.

Say where the constant lives: lift from the operator directly, not through a graph, and
document the offset on `to_graph()` and `from_graph`.

### B5. Scope list

Missing from plan:12-23, with the paths as the plan has them today:

- `docs/api/qarp.problems.rst`. Every public package has a hand-written page there, and
  `scripts/ci/check_api_inventory.py` fails a package without one.
- `docs/index.rst`. Its toctree lists each narrative page (`source/graphs`, …), so
  `source/problems` goes there.
- `CHANGELOG.md`.
- `docs/contributions/README.md`. The index row is in the PR but not in the list.

Not needed: `docs/source/api.rst` (plan:22, plan:230). It is a glob over `../api/*`.

Nothing is needed in `pyproject.toml`: `wheel.packages` is `["src/qarp"]`.

B6 moves most of these paths; its list replaces this one if the package becomes a
toolkit. `CHANGELOG.md` and the index row are needed either way.

### B6. Placement: the package is a domain toolkit

`toolkits_layer_plan.md` adds `qarp.toolkits`, one layer for domain code that core never
imports. It defines a toolkit as "the classical side of one application domain": it
states a problem in that domain's terms, turns it into the objects core takes, and reads
results back (toolkits:53-56). That is this plan. The toolkits plan says so itself: "#47
becomes `qarp.toolkits.optimization`", and its follow-up "takes the Protocol route"
(toolkits:144-146).

What changes in this plan if the layer is accepted:

- **Paths.**
  - The package is `src/qarp/toolkits/optimization/`, declared in
    `qarp.toolkits.__all__`. The edit to `src/qarp/__init__.py` (plan:18, plan:55-57)
    goes away.
  - Tests go to `tests/test_toolkits/test_optimization/`.
  - The example goes to `examples/toolkits/optimization/`.
  - The API page is `docs/api/qarp.toolkits.optimization.rst`.
  - The narrative page is `docs/source/toolkits/optimization.rst`, linked from
    `docs/source/toolkits.rst` (toolkits:154-164).
- **Rules** (toolkits:61-85, toolkits:97-118). The plan already obeys the ones that can
  be read off its API sketch:
  - it defines no block or algorithm class (plan:58);
  - it needs `QubitOperator`, `Graph`, `graph_to_cost_hamiltonian` and
    `qubit_operator_to_graph`, all of which are in the `__all__` of `qarp.operators` or
    `qarp.graphs`.

  It must import `QubitOperator` from `qarp.operators`, never from `qarpx` (S4).
- **The follow-up.** plan:129-134 has `QAOA` and `PCE` take the problem class directly.
  Core would then import a toolkit type, which the layer forbids. The route is a
  Protocol declared in core and stated in core types (toolkits:119-127).
  `to_cost_hamiltonian() -> QubitOperator` is that plan's example, not an agreed
  interface; designing it belongs to this plan or to its follow-up.

Order: #58 is a Draft and not green-lit. This plan can be revised and green-lit against
it once it is green-lit, and the implementation lands after #58 merges, because
`qarp/toolkits/__init__.py` and its conventions test come from there.

Blocker because both paths are unreleased today, and moving a public package after a
release is a breaking change (toolkits:43-45).

## Should fix

### S1. The penalty form is unstated

plan:89 fixes `penalty` as a required float and says nothing else. State
`P · (expr − rhs)²` with `P > 0`, and reject `P ≤ 0`. State that a constraint expression
must be linear: squaring a quadratic one gives degree 4, past the cap of plan:73. State
that `x · x` reduces to `x`; plan:74 and plan:166 allow only `i < j` keys, so without the
rule the square of a constraint has nowhere to put its `x_i²` terms.

### S2. `==` returning a `Constraint` breaks ordinary Python

plan:82-88 handles hashing only. With `__eq__` returning an object, which is truthy:
`x in [y, z]` is `True`, `[x].index(y)` is `0`, and `x != y` is `False`, for distinct
variables. Lists of variables are the natural way to build a sum. Either make
`Constraint.__bool__` raise `TypeError`, as Pyomo does, or use `.eq()`. `QubitOperator`'s
`==` returns a `bool`, so this would be the one type in qarp where it does not.

### S3. Say what the lift does with each input

plan:103-109 defines `from_graph` and `from_qubit_operator` for the good case only. On
`develop`, through `qubit_operator_to_graph`:

- a complex coefficient `1 + 2j` becomes `1.0` with no error;
- a symbolic coefficient raises `TypeError`;
- an `X` term and a three-qubit term raise `ValueError`;
- a graph with a self-loop raises `ValueError` in `graph_to_cost_hamiltonian`.

The last one means the notebook workflow plan:36-40 gives as the motivation cannot be
lifted by `from_graph`. Say which of these are errors of the new API and with what
message, and add a row for each.

### S4. The package does touch `qarpx`

plan:58-64 says the package "never touches `qarpx` itself", so the rule against building
`qarpx` objects at module scope or in `parametrize` lists does not bind its tests.
`QubitOperator` is `qarpx.QubitOperator`. The hand-built operators of plan:209 are such
objects: parametrize over coefficient tuples and build inside the test.

### S5. The operator set is inconsistent

- plan:169 makes `Expression.__mul__` scalar only, while plan:158 lets
  `BinaryVariable.__mul__` take an `Expression`. So `x * (y + 1)` works and `(y + 1) * x`
  does not, though both have degree 2. plan:73-76 puts the cap on degree, not on operand
  order.
- `Expression` has no `__radd__` or `__rmul__` (plan:165-172), so `sum(expressions)` and
  `2 * expr` raise.
- plan:82 lists `<=` and `>=`; plan:94-102 and plan:177 exclude inequalities. Say that the
  two operators raise, with what message.
- There is no `maximize` (plan:184). Say that maximising is minimising the negation, or
  add it.

### S6. Variable identity is unchecked

`BinaryVariable(index, name)` is public and can be built on its own (plan:153), while a
problem also owns `variables` (plan:181-183). Nothing says what happens when an expression
mixes variables of two problems with the same index, when an index is at or past
`n_variables`, or when two names collide. State the rule and test it.

### S7. Test rows to add or tighten

- plan:203, plan:204, plan:206 say "a fixed small expression". Name the expression and
  the expected coefficients now; the template asks for oracles that can be written before
  the code.
- plan:211: the brute force has to evaluate the objective by hand, not through `evaluate`
  and `is_feasible`, or the row checks them against themselves.
- Error cases from S1, S3 and S6, the `x · x` rule, and the identity hash.
- plan:213: the hand-off to `QAOA` runs only in the nightly notebook. Put an
  `argmin(diag H) ==` brute-force optimum check in the gate; it comes free with the row of
  B3.

### S8. Tighten the Lucas row

Keep plan:212, with what B3 says it cannot see. The row should state that the constraint
form gives `(A/4)(Σ n_i s_i)²` under the map of B2, and that the identity term is
compared too. The instance `[3, 1, 1, 2, 2, 1]` has a perfect partition, so its optimum is
0 and ten-fold degenerate; say so, or the test will look for a unique minimum.

### S9. `BinaryVariable` and `Expression` duplicate each other

plan:152-162 and plan:165-172 give each class its own arithmetic operators, and the two
sets differ. That difference is where S5's first two points come from. A variable is an
expression with one linear term. Make `BinaryVariable` a thin subclass of `Expression`,
or a function that returns one, and the plan has one operator set: `(y + 1) * x`,
`sum(expressions)` and `2 * expr` then work because `x * (y + 1)` does.

If the two classes stay separate, say what `BinaryVariable` carries that an `Expression`
does not, and list the operators once for both.

### S10. One file per class creates import cycles inside the package

plan:13-17 and plan:53-55 put the four classes in four private modules, "matching
`qarp.graphs`'s `_graph.py`/`_utils.py` split". `qarp.graphs` splits by concern, not by
class. Here each module needs the next: `_variable.py` returns `Expression` and
`Constraint` (plan:154-161), `_expression.py` returns `Constraint` (plan:171), and
`_constraint.py` holds an `Expression` (plan:176). That works only with imports inside
functions.

Two modules follow the dependencies: the algebra (variable, expression, constraint) and
the problem with its compile step. With S9 the algebra is one class and a constraint.

### S11. The compile step has no stated home

plan:71-72 keeps every conversion in `qarp.graphs`. B2 shows the binary-to-spin map is
new code, so the plan has to say where it lives. It belongs in this package, next to
`to_cost_hamiltonian`: `qarp.graphs` works in Ising weights throughout and has no use for
a binary form. `to_graph()` can still call `qubit_operator_to_graph` on the result, with
the offset of B4 documented.

If Q1 is answered with a function pair for `PCE`, that is a second compile target; name
its module in the same place.

## Nits

- **N1.** plan:8-11: the Green-lit header holds the template's placeholder text. It
  should be empty.
- **N2.** plan:217: one phase holds the whole contribution. Splitting the expression
  algebra from the compile step would give the B3 row its own phase.
- **N3.** plan:105 and plan:130 say `Problem`; the class is `OptimizationProblem`.
- **N4.** plan:31-34: `PCE` does not take a `QubitOperator` (B1). The reference
  `pce.py:405` lands inside the signature; the class starts at `:403`.
- **N5.** plan:18: the namespace also has to be named in the `qarp` package docstring, or
  `tests/test_conventions_exports.py:110-121` fails. With B6 the same holds one level
  down, for the docstring of `qarp.toolkits`.
- **N6.** No row covers import cost. `test_import_qarp_is_thin`
  (`tests/test_conventions_exports.py:140`) catches an eager import, which is enough; say
  so in the plan.
- **N7.** #55 edits the same docstring and `__all__` lines of `src/qarp/__init__.py`, plus
  `docs/index.rst` and `CHANGELOG.md`. The overlap is textual; whichever lands second
  rebases. With B6 only the `CHANGELOG.md` overlap is left.

## Questions for the humans

- **Q1.** `PCE`: a function pair from the toolkit, a core Protocol that `PCE` accepts, or
  `PCE` out of this plan? B1 lists what each means.
- **Q2.** Tier. plan:6 says Standard. As a top-level package it would be Structural: the
  tier table gives Standard as "extension of existing abstractions", plan:50 says "New
  public package, no change to existing abstractions", and a new name in `qarp.__all__` is
  §15 territory. As a tenant of `qarp.toolkits`, whose own plan carries the §15 edit,
  Standard is defensible. Which, given B6 and Q4?
- **Q3.** `==` on variables: keep the overload with a raising `__bool__`, or `.eq()`?
- **Q4.** Does the map of B2 go into `qarp_conventions.md`, or into the toolkit's own
  page? If into the conventions, the plan names the edit and Q2 is Structural.
- **Q5.** plan:191 fixes `n_qubits == n_variables`. Is that part of the contract? It rules
  out integer and one-hot encodings later.

## Not verified

- The equation number in plan:212 ("Lucas (2014), §2.1, eq. 2.1") was not checked against
  the paper. The formula was checked numerically, as B3 and S8 say.
- The Sphinx build and `check_api_inventory.py` were not run; B5 rests on reading the
  script and the existing pages.
- `PCE` itself was not run end to end. B1 rests on its signature and on calling its
  default classical function on the instance's graph.
- B6 rests on reading this plan's API sketch against the toolkits plan. The toolkits plan
  is not green-lit, and its conventions test does not exist yet, so nothing was run.
