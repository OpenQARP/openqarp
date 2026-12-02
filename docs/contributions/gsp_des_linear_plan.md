# Implement GSP for linear and nonlinear differential equations across encodings

**Status:** Planned
**Author:** Annie E. Paine (+ Codex)
**Date:** 2026-12-01
**Revised:** 2026-12-02
**Tier:** Structural
**Branch:** feature/GSP-DEs
**Green-lit:**
**Scope:** The explicit implementation boundary is listed below. This revision
changes only this planning document. It replaces the earlier linear-only design
with the complete project requested on 2026-12-02. The existing filename
`gsp_des_linear_plan.md` and original index entry remain for link continuity;
this document now governs both linear and nonlinear work, including explicit
residual projection, subdomain assembly and a supported custom-matrix route.

New files proposed for implementation:

- `src/qarp/operators/differential_equations.py` (the sole public numerical API)
- `src/qarp/operators/_differential_equations/__init__.py`
- `src/qarp/operators/_differential_equations/_contracts.py`
- `src/qarp/operators/_differential_equations/_chebyshev.py`
- `src/qarp/operators/_differential_equations/_grid.py`
- `src/qarp/operators/_differential_equations/_assembly.py`
- `src/qarp/operators/_differential_equations/_projection.py`
- `src/qarp/operators/_differential_equations/_direct_sum.py`
- `src/qarp/operators/_differential_equations/_recovery.py`
- `src/qarp/blocks/_primitives/differential_operator_blocks.py`
- `src/qarp/blocks/_state_preparation/evaluation_state_block.py`
- `src/qarp/blocks/_state_preparation/repeated_product_block.py`
- `tests/test_operators/test_de_contracts.py`
- `tests/test_operators/test_de_encodings.py`
- `tests/test_operators/test_de_assembly.py`
- `tests/test_operators/test_de_projection.py`
- `tests/test_operators/test_de_direct_sum.py`
- `tests/test_operators/test_de_recovery.py`
- `tests/test_blocks/test_primitives/test_differential_operator_blocks.py`
- `tests/test_blocks/test_state_preparation/test_evaluation_state_block.py`
- `tests/test_blocks/test_state_preparation/test_repeated_product_block.py`
- `tests/test_algorithms/test_composite/test_gsp_des_linear.py`
- `tests/test_algorithms/test_composite/test_gsp_des_nonlinear.py`
- `tests/test_algorithms/test_composite/test_gsp_des_existing_problems.py`
- `examples/algorithms/composite/mwe_gspdes.ipynb`
- `docs/api/qarp.operators.differential_equations.rst`

Existing files proposed for implementation edits:

- `src/qarp/operators/__init__.py`
- `src/qarp/blocks/_primitives/__init__.py`
- `src/qarp/blocks/_state_preparation/__init__.py`
- `src/qarp/blocks/__init__.py`
- `tests/strategies.py`
- `tests/test_blocks/test_state_preparation/test_prepares_known_state.py`
- `docs/source/operators.rst`
- `docs/source/blocks.rst`
- `docs/source/algorithms.rst`
- `docs/api/qarp.operators.rst`
- `docs/contributions/gsp_des_linear_plan.md`
- `docs/contributions/README.md` (existing index entry only; no new contribution)

All work remains on the existing `feature/GSP-DEs` branch, preserving its
capitalisation as explicitly requested. Do not create or rename a branch.
Preserve unrelated working-tree changes. Implementation, examples and review
belong to the same contribution and PR.

---

## Why

The adjacent research checkout's `qarp/GSP_DEs_results/GSP_DEs_blocks.py`
and RC/Fisher-KPP notebooks contain the algorithm's main mathematical pieces,
but assemble them through encoding-specific functions and repeated notebook
code. The final project needs a supported common API, actual circuit blocks,
both Hamiltonian constructions, correct nonlinear lifting, solution recovery,
and two independently checked educational examples.

The scientific reference is
[Effective-Hamiltonian Quantum Solvers for Differential Equations:
Alternative Constructions and Function Encodings](https://arxiv.org/abs/2609.26330).
The prototype is migration evidence, never a runtime dependency or sole oracle.

The deliverable supports scalar, one-dimensional linear and polynomial
nonlinear DEs with value/derivative data, using weighted Chebyshev coefficients
or grid-value amplitudes. The public workflow is the same for either encoding:
choose a representation, construct terms and conditions, assemble a compatible
residual, form H0 or Hb, prepare a low-energy state, recover physical scale and
evaluate/plot the function. An additional encoding implements one documented
interface; Hamiltonian builders, circuit wrappers and the walkthrough do not need
new branches based on its concrete class.

## Design

### 1. Fit openqarp's existing layers

Follow `docs/contracts/qarp_conventions.md` §§1, 6, 13-15 and 17-19:
LSB indexing, radians, phase-exact controlled circuits, the existing build
lifecycle, engine-owned execution, canonical parameter binding and independent
oracles. No convention edit, engine rewrite, C++/ABI change or new dependency
is proposed.

Expose `qarp.operators.differential_equations` as a qualified namespace,
listed in the operators package's sorted `__all__` and justified in its
docstring (§15). Its public façade re-exports private implementations and
declares its own `__all__`. Do not also flatten those functions or encoding
types into `qarp.operators`.

Use existing `VQE`, `QarpEngine`, `ScipyOptimizer`,
`LinearCombinationUnitaries`, `BlockEncodingBlock`, state synthesis and
overlap primitives. Numerical problem assembly does not execute circuits.
There is no new solver class and no duplicated `solve_linear` /
`solve_nonlinear` loop. Users can pass the same Hamiltonian to another
compatible ground-state method.

Dense numerical maps and generic Pauli/LCU synthesis are the first
implementation. Document their memory/circuit growth and distinguish them
from specialised efficient encodings. Never claim a speedup from the dense
reference workflow.

### 2. Common encoding and operator contracts

Introduce a narrow structural `FunctionEncoding` protocol and concrete
`ChebyshevEncoding` and `GridEncoding` value/configuration objects.
There is no existing DE encoding abstraction to extend. The protocol is a
numerical extension seam, not another circuit inheritance hierarchy.

The common methods cover identity/value mapping, differentiation, known
multiplication, products of unknown functions and their derivatives, evaluation
rows, representation of known functions, and selection of a compatible
residual representation. Both primitive encodings and DirectSumEncoding
return the same records:

- `FunctionSpace`: dimension and a stable semantic signature. The signature
  includes representation family/version, physical domain, weights or node
  coordinates, and ordered tensor factors. Display names do not establish
  compatibility. Include a distinguished scalar space as the tensor unit;
  flatten nested tensor spaces and remove only this scalar unit. A one-point
  grid is a function space, not automatically that scalar unit. Thus lifting
  an operator by scalar reference rows keeps its original output space.
- `FunctionVector`: an owned, finite, unnormalised vector, its space, and
  representation metadata, including any approximation used to load a
  callable. Physical source values must not be normalised on construction.
- `FunctionOperator`: an owned finite matrix, input/output spaces and
  description. It supports scalar multiplication, addition and composition
  with space checks. DE assembly also retains the base factor space,
  polynomial degree and reference identity; reject mixing already-lifted
  terms built with different reference functionals. Expose `.matrix`
  without exposing writable storage. A projected DE operator may also carry
  an immutable ResidualProjection provenance record, as specified below.
- `ResidualProjection`: immutable root operator/RHS, cumulative linear
  map, and optional selected indices, exposed through a projected
  operator's .projection property. Diagnostic provenance is not an
  inverse or a new solution encoding.
- `ReferenceCondition`: a one-copy evaluation/linear-functional row and a
  known nonzero physical value; its dimensionless functional is r=e_s/d_s.
- `PolynomialTerm`: a scalar or represented known coefficient and a nonempty
  tuple of derivative orders. For example (0,0) means f*f and (1,0) means f'*f.
- `AugmentedSystem`: complete C, physical RHS c, input space, common polynomial
  degree, condition labels, row weights and optional reference metadata.

Arrays are copied and read-only. Representations, row locations, dimensions
and tensor degree must match before operators are added or composed.
Matching shape alone is insufficient. Low-level raw-array Hamiltonian helpers
remain available but explicitly cannot check semantic alignment.

The interface takes an explicit common output encoding when terms share
residual rows. `residual_encoding(terms)` plans sufficient Chebyshev degree
or matching grid residual points. It does not silently project or truncate.
An arbitrary new encoding only implements the documented protocol and
semantic signatures. Generic assembly and block classes use the protocol,
not an isinstance/switch on the two built-in encodings. Prove this with a
test-only small third primitive encoding in addition to the production
DirectSumEncoding adapter. DirectSumEncoding composes existing bases;
this contribution does not introduce a third production basis family.

Solution dimensions are powers of two for the supplied VQE examples.
Residual dimensions may be non-powers of two, as with interior grid rows.
Numerical residual spaces keep their true sizes; circuit padding is separate.

### 3. Core operators in both encodings

All methods describe mathematical, generally non-unitary maps. A nonlinear
product becomes a linear map only on the tensor input space; never describe
it as a deterministic gate acting nonlinearly on a single unknown state.

**Weighted Chebyshev encoding**

For N=2**n, phi_j(x)=w_j*T_j(xi), w_0=1/sqrt(N),
w_j=sqrt(2/N) for j>0, xi=(2*x-left-right)/(right-left).

- Differentiate weighted coefficient columns with the physical-domain chain
  rule. Support order zero and any nonnegative order; derivatives above
  polynomial degree are zero.
- Known multiplication uses represented ordinary-polynomial data converted
  to the declared weighted space. Offer an explicit constructor from ordinary
  Chebyshev coefficients in xi as well as callable interpolation with its
  approximation recorded. A physical-coordinate multiplier x has ordinary
  coefficients [(left+right)/2, (right-left)/2].
- Product maps use Chebyshev product identities and support two or more
  copies, mixed derivatives and a known prefactor. Plan degree growth from
  all factors; reject an insufficient output basis.
- Embedding into a larger weighted basis changes coefficients by
  w_input/w_output, not just zero padding. All terms, including sources and
  constant functions, use the same output weights.
- Evaluation rows are phi(x).T D**order. Classical function evaluation
  does not conjugate the coefficient vector.
- No implicit spectral truncation or extrapolation outside the domain.

**Grid/amplitude encoding**

Use finite, ordered uniform grids for this implementation. `GridEncoding`
can represent N solution values or an M-row residual grid with its real size.

- The interval scheme supplies first derivatives (u[j+1]-u[j])/h and
  corresponding midpoint value maps (u[j+1]+u[j])/2.
- The central scheme supplies first and second three-point derivatives
  on the same interior points, with the corresponding value-selection map.
  No periodic wrapping, ghost cells or implicit boundary equations.
- Known multiplication is diagonal at the declared output points.
- A product is formed by evaluating each factor, including its derivative,
  on the common residual points and then multiplying there. Thus the
  interval discretisation of f**2 is (Qf)**2; it is not silently replaced
  by Q(f**2). At interior nodes the map selects matching tensor amplitudes.
- For p factors on nodal data, N_p=sum_j |j><j|**tensor(p).
  For midpoint/derivative factors, compose the appropriate value/derivative
  maps on each tensor factor before pointwise multiplication.
- Nodal evaluation selects an amplitude. Support order-1/2 derivative
  evaluation with the specified central interior or second-order one-sided
  endpoint stencil. Reject insufficient grids and unsupported orders.
- Off-grid value evaluation requires explicit `interpolation="linear"`;
  default evaluation is at grid nodes. Interpolation is a readout choice,
  not a hidden change to the DE discretisation.

For residual grids, preserve the ORIGINAL physical domain separately from the
interval spanned by residual nodes. `from_points(..., domain=...)` accepts
explicit original-domain metadata. A one-point residual grid is valid for
sampling and products; derivative requests still require enough input nodes.
Residual derivative maps are always constructed from the solution grid,
not by differentiating an already shortened residual grid.

The grid endpoint derivative rows are explicit: at the left endpoint,
first derivative [-3,4,-1]/(2*h) requires three nodes and second derivative
[2,-5,4,-1]/h**2 requires four; reflect them with the appropriate derivative
parity at the right endpoint. Order-zero maps sample/evaluate values.
Reject off-grid derivative readout and unsupported interior stencil orders.

Known coefficient vectors require compatible physical domains. Spectral
coefficients declare their finite polynomial degree; plan its complete
growth without guessing degree from floating-point zeros. Grid coefficient
samples must match the chosen residual points; re-evaluate or explicitly
interpolate known data onto those points before multiplication. Do not
silently interpolate a coefficient from a different grid.

`encode(method="native")` uses Chebyshev-Gauss interpolation with N points
for the spectral encoding and direct point sampling for the grid encoding.
Record the actual method/degree/nodes and broadcast a scalar callable result
to the sample points. Callable loading need not be exact; exact ordinary
Chebyshev coefficient loading is separate. Planning the left-hand-side
operator does not automatically resolve an arbitrary source: its loading
approximation is recorded independently in the selected output space.

Both encodings validate nonnegative integer orders, sufficient dimensions,
finite data, ordered nonzero-length domains and compatible outputs. Preserve
complex coefficients and states even though the first examples are real.

### 3a. Preserve explicit residual choices and custom assembly

These additions preserve the Airy row-selection and composite-wall patterns
already used in the research checkout. They extend the numerical interface
and use the existing Hamiltonian builders, recovery functions and
FunctionOperatorBlock; introduce no new circuit hierarchy or solver.

**Explicit row restriction and general residual projection**

Add `project_residual(operator, rhs=None, *, rows=None, projection=None)`.
Exactly one of rows/projection is supplied. It returns the transformed
FunctionOperator and FunctionVector together, applying A_new=P@A and
rhs_new=P@rhs. None denotes a zero RHS in the original residual space.
A rows selector must be a nonempty ordered sequence of unique valid indices;
a general projection is an explicit FunctionOperator whose input space
matches A's output space. Repetition, weighting or row combinations belong
in that explicit map rather than an ambiguous selector.

Preserve the input solution/tensor space, polynomial degree, reference
metadata and selected row order. The explicit P used by this helper is a
generic linear residual map, not another polynomial unknown. Its left
composition must transport A's DE context unchanged; incompatible declared
contexts are rejected rather than inferred from equal dimensions.

Attach an immutable ResidualProjection record to the returned operator's
.projection property. The record owns the original unprojected operator/RHS,
the cumulative residual map and the selector indices where applicable.
Diagnostics take this record, not an attempt to invert P. For chained
projections P1 then P2, retain the same root operator/RHS and use cumulative
P2@P1. Validate that a supplied intermediate RHS equals the recorded
projected RHS; to change the physical source, restart from the root pair.
None still denotes an explicit zero RHS, not a hidden reuse of an earlier
nonzero source. Preserve full-versus-selected provenance through
homogenisation/lifting, or require the transformation to restart from the
recorded root pair if that provenance cannot be transported exactly.

Selecting
coefficient rows does not create a newly normalised smaller Chebyshev
basis. The selected output space retains the parent basis/weights or
physical node coordinates. Do not apply the selection to boundary/interface
conditions automatically. Project the DE operator and source before
augmenting with the independently specified conditions.

For exact reproduction of spectral row choices after degree expansion,
provide ChebyshevEncoding.coefficient_projection(rows, target_basis=None).
It builds P from the source encoding to selected rows of the declared
target basis on the SAME physical domain. At retained degree k,
P[k_selected,k]=w_source[k]/w_target[k]. The default target is the source
basis, preserving its weights. Reject unavailable target degrees or domain
changes. The selected output is a residual subspace, not an implicit
complete function basis with a new dimension-dependent weight convention.

This supports the Airy choice of the first N-2 residual coefficient rows
after constructing differentiation and coordinate multiplication in a
sufficiently large common basis. Projection is an explicit discretisation:
zero projected residual does not imply zero full residual. Retain both
full and projected residual diagnostics, with separate norms and weights.
A general P need not be orthogonal. For H0 the DE contribution is
norm(P@(A@u-b))**2, with metric P.conj().T@P on the original residual.
For Hb, project the DE pair first, append the independently specified data,
and construct the projector from the resulting COMPLETE RHS. These choices
define a new finite objective; projecting a previously built H is not the
same operation. A zero projected DE source is legal when later data makes
the complete augmented RHS nonzero. Check Hb's nonzero-RHS precondition only
after augmentation. Never conjugate P when transforming the source.
Keep the chosen P fixed through a continuation run unless a change
is declared as part of a different discretisation.

**Subdomain/direct-sum representation and interface rows**

Add DirectSumEncoding(parts, labels=None), a composition of conforming local
encodings rather than a third primitive basis family. Initially require an
ordered finite partition of one physical interval into adjacent subdomains
with disjoint interiors. Validate adjacency explicitly, without silently
snapping mismatched endpoints. Each part may use its own domain, resolution,
uniform grid spacing or basis; reuse local protocol methods, including mixed
Chebyshev/grid parts. Arbitrary meshes and multidimensional geometry remain
outside scope.

For local vectors u_i, the global vector is CONCATENATION, u=[u_0;u_1;...],
with dimension sum(N_i), not tensor multiplication with dimension prod(N_i).
Record an explicit direct-sum space kind, ordered parts, offsets and local
normalisations. It must never compare equal to a tensor space of the same
dimension. Use exactly the same canonical direct_sum_space factory for
DirectSumEncoding.space and for helper input/output spaces; labels are
display-only. Canonicalisation flattens nested direct sums in leaf order
and derives offsets from each leaf dimension, while preserving all leaf
basis weights, domains and signatures. A one-part direct sum retains its
direct-sum tag, and scalar direct sums are not tensor scalar units.
Expose readonly canonical parts/offsets/interfaces and a restriction(i)
operator S_i that extracts the local vector from the global one.
Offsets are packed BASIS-INDEX offsets, not disjoint qubit-wire offsets;
use local_matrix @ S_i for local rows in the global solution frame.

Add direct_sum_space, direct_sum_vectors and direct_sum_operators for the
corresponding concatenated/block-diagonal algebra. Combining vectors does
not normalise any local vector. There is one global eta and one global
normalised solution state; independently normalising subdomains would lose
their relative values and phases. Known coefficient/source vectors can be
assembled from separately sampled local functions, including distinct
one-sided values at a material interface. Split each coefficient/source
vector using ITS OWN direct-sum space offsets, which can differ from the
solution offsets after spectral expansion or residual row selection.

direct_sum_operators constructs the numerical block diagonal with input
and output spaces built independently from the respective local spaces.
It may promote compatible unlifted degree-one maps without references to
a degree-one global DE context. Otherwise it is a generic block map; it
must not invent a global nonlinear/reference context from leaf metadata.
Assemble nonlinear terms through DirectSumEncoding with the declared
global reference instead. Local block encodings have separate LCU norms:
never use their normalised encoded submatrices as the physical diagonal
blocks. Assemble the original numerical maps first and apply the common
LCU adapter once, retaining one global lambda_norm.

DirectSumEncoding implements the common protocol by delegation to its
parts. Linear value/derivative/multiplier maps are block diagonal. Residual
planning delegates locally and concatenates the resulting residual spaces;
a local projection can be made before block-diagonal assembly. For a
degree-p pointwise product, its local output block is
P_i @ tensor(S_i,...,S_i), where P_i is the local product map. Stack those
blocks into the direct-sum output. The input is the p-fold tensor of the
WHOLE global space. Cross-subdomain tensor amplitudes must not contribute
to a local pointwise product. A block diagonal of local P_i has a different
input space and must not be passed off as this operator. Reference lifting
uses the one global functional/scale and the existing degree-p helpers.

At a shared interface, require side="left" or side="right" for evaluation;
raise on an ambiguous side=None instead of averaging two traces. At other
points use the unique containing part. Keep duplicate grid interface
coordinates as different local degrees of freedom. Their equality is a
condition, not a consequence of deduplicating the grid. The side option
also applies to evaluation-state preparation and classical readout.
Single-domain encodings accept the same option; where there is a unique
trace it does not change the result. Only None/"left"/"right" are valid
side values. At an interface, "left" means the limit from smaller physical
x and "right" from larger physical x, independent of storage names. Outside
the full domain evaluation raises; no extrapolation is implicit. Derivative
orders use the SAME positive-x coordinate on both sides. Grid endpoints
therefore use their local one-sided derivative stencils, not outward-normal
derivatives. Jump signs in interface_condition are left-minus-right.

Add interface_condition(encoding, x, order=0, left_weight=1,
right_weight=1) to construct left_weight*e_left-right_weight*e_right
at a declared interface. In the composite wall, continuity is order zero
with unit weights; flux continuity is order one with weights k_L and k_R.
The caller supplies a zero or known jump RHS via the usual condition
helpers. Conditions can be used in H0/Hb and reference-lifted for nonlinear
assembly without a separate interface solver.

Numerical direct sums retain their actual total size. The supported VQE
route requires a power-of-two solution dimension, e.g. two four-dimensional
parts produce an eight-dimensional state. Reject an incompatible dimension
clearly at that route; do not silently pad Hamiltonian columns and create
spurious zero-energy candidates. General block encodings still expose
padding/valid subspaces under the existing contract. A general padded-
subspace ansatz is not added by this change.

**Documented custom-matrix construction**

Make FunctionOperator.from_matrix the supported numerical escape hatch.
It accepts the caller's finite matrix, explicit input/output spaces,
description and optional declared DE degree/base-space/reference context.
Require a two-dimensional finite real/complex numeric matrix with shape
(output_space.dimension, input_space.dimension), and positive space
dimensions. Copy the data and publish read-only arrays; no normalisation,
padding, Hermitianisation, truncation or loss of imaginary parts occurs.
Both spaces must have explicit semantic signatures; a label alone does
not establish compatibility.

Generic maps omit all DE context. Declared DE context requires both a
positive integer degree and a base_space, with input_space exactly equal
to tensor_space(base_space,...,base_space) at that degree (the one-factor
canonical case is base_space). A declared reference must be a finite,
nonzero-valued ReferenceCondition on that SAME base space. Reject partial
or inconsistent declarations, including a tensor/direct-sum mismatch
with equal dimensions. Metadata is a caller declaration, not proof that
the matrix implements the stated DE. Downstream assembly must preserve
or explicitly validate it, never guess degree from shape. Use generic
context for a residual projection and preserve the projected operator's
context by the dedicated helper.

Allow custom derivative/stencil, projection and residual maps to use the
same checked composition, H0/Hb helpers and FunctionOperatorBlock.
Distinguish residual constraints B from already assembled Hamiltonian
penalties K: a constraint contributes B.conj().T@B, while a supplied
Hermitian PSD penalty contributes mu*K DIRECTLY, with mu>0. Passing K as
a constraint would contribute K**2 and change the objective. A generic
matrix wrapper cannot decide this meaning for the caller. Document the
explicit addition and Hermiticity/PSD validation of K; do not automatically
square it or claim that any custom matrix is a valid PSD penalty.
For example, a five-point derivative can be supplied without implementing
a complete new encoding. Document native LSB basis indexing and how to
describe its residual locations/normalisation. Structural checks do not
prove a supplied stencil correct; require an analytic polynomial oracle
for the documented custom derivative example.

Raw-array Hamiltonian helpers remain available for rapid numerical work.
Adapting a matrix does not advertise built-in support for every custom
discretisation or nonuniform grid; users explicitly supply the map and
its spaces. For repeated reuse, implement a full conforming encoding.

**Compatibility coverage and the single MWE**

Add regression coverage for the existing Airy projected spectral system
and composite-wall subdomain construction using analytic/SciPy references.
Do not import functions from research notebooks into library tests.
Document projection, subdomain/interface and custom-matrix examples in the
existing library narrative/API pages. The only new notebook remains
examples/algorithms/composite/mwe_gspdes.ipynb, with the existing RC and
Fisher sections and all eight required cases. Its small operator-encoding
check can demonstrate the custom-matrix route; no extra Airy/wall MWE
or expansion of its main problem matrix is required.

The Airy regression uses u''-x*u=0 on [-6,3], u(0)=Ai(0),
u'(0)=Ai'(0), and the first N-2 DE coefficient rows with original
N-coefficient weights. At N=16 a tiny selected residual is compatible
with about 0.036 maximum function error; require max error <=0.05 on 65
points and do not assert exact physical recovery. At N=32 require <=1e-4
for both H0/Hb numerical ground-state reconstructions and record the full
residual separately. Independent direct solution of the projected linear
system is an additional conditioning comparison, not the sole oracle;
SciPy.special.airy is the physical reference.

The wall regression uses interface=0.4, k_L=1, k_R=10 on [0,1] with
u(0)=1, u(1)=0 and four local coefficients/values per part. Require
maximum function, continuity and flux errors <=1e-8 for H0/Hb using
Chebyshev/Chebyshev, grid/grid and Chebyshev/grid parts. This tolerance
covers numerical eigensolver conditioning; the analytic solution is
piecewise linear and exactly representable in each chosen local space.

### 4. Actual blocks through the same public API

Provide these encoding-independent block classes, exported from `qarp.blocks`:

- `FunctionOperatorBlock(operator)`: general rectangular-map encoding.
- `DerivativeBlock(encoding, order, output=...)`.
- `MultiplierBlock(encoding, coefficient, output=...)`.
- `ProductBlock(encoding, derivative_orders=(0,0), coefficient=1, output=...)`.
- `EvaluationStateBlock(encoding, x, order=0)`.
- `RepeatedProductBlock(base, copies)`.

Each operator class extends `CompositeBlockBase` directly and delegates
through a shared private adapter to the same `BlockEncodingBlock`.
The convenience classes call the numerical encoding methods; the general
adapter supports embeddings, evaluation/constraint rows and assembled
residuals too. The earlier proposed separate Chebyshev/grid circuit class
families are replaced by this uniform surface before implementation.

Retain unpadded operator data, input/output dimensions, ordered input factors,
padded dimension, normalisation `lambda_norm`, encoding ancilla wires and
system wires. Pad rectangular A only inside the circuit adapter to an
S-by-S matrix, where S is the smallest power of two at least as large as
either dimension, with at least one system qubit (S>=2) for the existing
circuit adapters. Keep true scalar/one-point dimensions in the metadata.
For a encoding ancillas on the existing low-index wires, extract the system
block as U[::2**a, ::2**a] = A_padded/lambda_norm. Input/output valid subspaces
remain explicit. Local metadata survives whole-block target remapping.
Success amplitudes are subnormalised and probabilities input dependent.

Avoid the existing ndarray LCU path's absolute 1e-12 coefficient cutoff:
it can erase an otherwise valid small nonzero map. In the shared adapter,
set matrix_scale=max(abs(A)), decompose A_padded/matrix_scale using existing
`LinearCombinationUnitaries(..., pad=False, tol=0.0)`, and pass the explicit
coefficients/unitaries to `BlockEncodingBlock`. Report the physical
lambda_norm=matrix_scale*lambda_scaled. Reject a non-finite/unrepresentable
normalisation clearly. This uses existing APIs without editing the generic
encoder. Exact-zero coefficients may be omitted; no numerical coefficient
truncation is implicit. Phase-exact comparisons allow floating-point error,
not an arbitrary global phase or undeclared synthesis approximation.

Zero maps are valid numerical results but their block-encoding constructors
raise a clear error because the LCU norm is zero. Never form the physical
Hamiltonian from padded columns: that would add false zero-energy states.

`EvaluationStateBlock` extends `SimpleBlock`, synthesises conjugate(row)
divided by its norm, exposes `feature_norm`, and declares
`PreparesKnownState` using the existing decorator. Reject zero rows.
Its bra overlap times the retained norm is the mathematical evaluation.
Reuse existing computational-basis preparation for the simple nodal case
where appropriate; the common evaluation block also handles derivative rows.
Pad the feature vector with zero amplitudes to its declared system width
before synthesis, retaining the true evaluation dimension and feature_norm.
Use at least one qubit for a scalar/one-point row. This also defines
`PreparesKnownState` on non-power-of-two numerical spaces.
Use phase-exact state columns and controlled tests, not modulo-phase oracles.

`RepeatedProductBlock` extends `CompositeBlockBase`, places copies on
disjoint consecutive registers and deliberately preserves the exact same
symbols in every copy. Parameter count equals the base block's, independent
of copies. It exposes a supported way to retrieve a single factor bound
with a symbol-keyed parameter mapping. Reuse safe Python composition;
`base ** p` is sequential repetition and must not implement this operation.
The block accepts `QarpBlock`, since it reads the Python parameter contract.
Require a unitary, measurement/reset-free state-preparation circuit and a
positive integer number of copies; validate its width against the factor
space before VQE. Preserve the caller's base circuit and wire placement.

Retain Python-side children in the supported `.blocks` bookkeeping list,
or implement the existing symbol-update hook, so the bound factor template
follows `set_symbols`, `replace_symbols` and `refresh_symbols`.
`factor_block(parameters=None)` applies those deferred operations, including
a pending dagger, and returns an independent local-wire factor. A supplied
map follows normal symbol-keyed binding rules. Test bind/rename/deepcopy/
dagger both before and after build and after whole-block target remapping;
do not read a stale unbound template or mutate the original.

### 5. Polynomial terms, lifting and physical normalisation

Let u=eta*f be the physical coefficient/value vector, with normalised f.
A degree-q term is T_q u**tensor(q). To combine degrees in a degree-p
operator, use the reference functional r=e_s/d_s, with r*u=1:

    lift_p(T_q) = tensor(T_q, r, ..., r)    # p-q additional factors
    lift_p(T_q) f**tensor(p)
        = (T_q f**tensor(q)) * (r*f)**(p-q).

A degree-zero source column g is homogenised by the OUTER product
g[:,None] * r_tensor[None,:], where r_tensor=r**tensor(p) is a row.
No reference row is conjugated: these maps implement polynomial products,
not Hermitian inner products. In particular, for physical DE residual F(u),

    (A_lift - outer(g,r_tensor)) @ f**tensor(p) = F(u) / eta**p.

This identity assumes r@u=1 and allows complex eta. It makes the exact-zero
equivalence precise; it does not identify normalised energy with the
unscaled physical least-squares norm. Never combine raw degree-1 and
degree-2 terms without this compensation.

The public tensor convention places factor 0 on the lowest qubits:
column index is i0 + N0*i1 + N0*N1*i2 + ... . Numerical tensor helpers
therefore use reversed NumPy kron order. Test distinct factors and
derivative orders; identical repeated states alone hide ordering mistakes.

`assemble_polynomial_terms` infers p from terms or checks an explicitly
requested degree, obtains all terms in one output representation, and
reference-lifts lower degrees. Degree-1 assembly needs no nonzero reference.
Mixed-degree nonlinear assembly requires a known nonzero reference in
this project and raises without one. A purely homogeneous same-degree
operator can be built without a reference, but physical scale still
requires sufficient data. Do not advertise linear Hb's reference-free
scale recovery as a general mixed-degree nonlinear capability.

Provide explicit helpers for tensor spaces/operators, lifting degree,
homogenising a source, relative conditions and lifting constraints.
For H0, apply each homogeneous one-copy condition to each register,
with stated positive weights (optionally averaged over copies).

For Hb, `lift_data_conditions` returns the complete, explicitly ordered
degree-p data set: one pure-power row tensor(e_l,...,e_l), RHS d_l**p,
for every supplied datum including the reference, followed by
tensor(e_l,r,...,r), RHS d_l, for each NON-reference datum. Include the
reference datum once if it was omitted by the caller. For p=1 return the
original linear data once, not duplicate powers/crosses. Coalesce exact
duplicate input data before this expansion and reject conflicting duplicates.

The pure powers detect data violations even when r@f vanishes; the cross
rows retain relative signs/phases that powers alone can lose. A cross-only
construction can introduce false zero-energy directions at r@f=0.
The specified row scales and default unit weights form part of the objective:
adding/removing redundant rows or normalising them changes that objective.

With a nonzero reference overlap, the pure reference row fixes the Hb
proportionality scalar alpha=(r@f)**p. The cross rows then imply
e_l@(f/(r@f))=d_l, and the DE rows imply F(f/(r@f))=g. Thus exact-zero
energy has the intended physical meaning on this nonzero-reference chart.
Additional rows are not a universal cure for reference-zero null states:
detect that overlap and check recovered physical residuals before claiming
a solution.

Also expose general tensor data rows for products of conditions, with RHS
the product of the physical values. The Fisher walkthrough shows the
pure-power and cross rows and explains their equivalence on a physical
reference-scaled product state. A regression must exercise a reference-zero,
boundary-supported trial state that would fool a cross-only construction.

Tests of lifting use nonunit-norm physical polynomials and complex-scaled
normalised factors. Testing only unit-scale inputs is insufficient.

### 6. Hamiltonians, data and supporting utilities

Provide both low-level matrix helpers and metadata-checked assembly:

- Relative row B=e_l-(d_l/d_s)*e_s, requiring d_s!=0.
- Linear source homogenisation A0=A-outer(g,e_s)/d_s.
  For degree p, subtract g*r**tensor(p) after polynomial assembly.
- System augmentation stacks DE/data rows and their physical RHS values.
  Positive row weights multiply BOTH row and RHS by sqrt(weight). There
  is no hidden row normalisation; retain labels and weights for diagnostics.
- H0=mu_DE*A0.conj().T@A0 + sum_l mu_l*B_l.conj().T@B_l.
- Hb=C.conj().T@C - outer(v,v.conj())/vdot(c,c), v=C.conj().T@c,
  is the ALGEBRAIC identity. Implement the equivalent stable Gram form:
  b=c/norm(c), R=C-outer(b,b.conj()@C), Hb=R.conj().T@R.
  This uses the complete augmented system and never materialises the
  residual-space projector. Scale the nonzero RHS before computing its
  norm so arbitrary global RHS magnitude does not trigger an absolute
  zero cutoff. Reject an exactly zero RHS.
  The expanded subtraction can lose the whole projected signal or create
  large negative eigenvalues through cancellation; it is not the numerical
  construction. Accept only roundoff-sized PSD/Hermiticity errors and
  report them with scale-aware tolerances; do not clip the spectrum.

Both builders accept linear or lifted polynomial input spaces and return
H on the original solution/tensor dimension. Include finite, shape and
Hermiticity checks; never silently regularise or remove null spaces.
A PSD construction does not imply uniqueness or zero approximation error.
Hb also annihilates ker(C).

Include these supporting functions/records:

- `system_diagnostics`: singular values, rank/nullity, and least-squares
  compatibility for linear systems. For lifted nonlinear systems, label
  these as unrestricted linear-algebra diagnostics only.
- `ground_state_spectrum`: eigenvalues, representative ground vector,
  ground-space dimension, gap ABOVE the full ground space, and normalised
  gap. All-degenerate/zero spectra have no such gap: return NaN. Default
  eigenvalue/rank tolerances are relative to the matrix/singular-value
  scale (atol=0, rtol=1e-9); a caller-supplied absolute tolerance has the
  matrix's units. Do not impose a max(1,norm(H)) scale floor that changes
  reported degeneracy just because H was multiplied by a small constant.
  Return the actual thresholds with numerical multiplicity/rank results;
  they are tolerance-defined diagnostics, not algebraic certificates.
  Ill-conditioned projected systems need a suitable explicit tolerance:
  use rtol=1e-12 for Airy spectrum/rank regression diagnostics, rather than
  assuming the default 1e-9 resolves its small positive spectral gaps.
- `scale_from_reference`: eta=d_s/(e_s@f), with finite and scale-aware
  near-zero overlap checks relative to norm(e_s)*norm(f); return the
  physical one-copy vector. Do not reject a valid condition merely because
  all its units were rescaled below an absolute 1e-12 threshold.
- `scale_from_rhs` for degree-1 systems only: eta=vdot(C@f,c) /
  vdot(C@f,C@f). Retain complex phase compensation and reject a vanishing
  denominator. A lifted RHS scale estimates eta**p, not eta; reject
  one-copy recovery from it without a reference rather than taking an
  ambiguous pth root.
- `residual_diagnostics`: separate physical DE and data residuals after
  scale recovery, with row weights and representation/discretisation
  clearly labelled.
- `function_error`: residuals and MAE, MSE, RMSE and maximum absolute error.
- `product_state_diagnostics`: compare a lifted trial state with the known
  base factor's tensor power; report fidelity/product mismatch. Do not
  implement arbitrary tensor root extraction.
- Optional `swap_symmetry_penalty`: a sum of I-SWAP over register pairs,
  with explicit weights. This reduces antisymmetric directions but does
  not certify a repeated-product state. It is a numerical penalty, not
  a new bespoke circuit or a nonlinear solver.

Recovery/evaluation and plotting stay separate. Library helpers return
data, not figures, printed reports, optimiser runs or persisted results.
For VQE, convert the physical unpadded H using existing
`LinearCombinationUnitaries(H, pad=False, tol=0.0).to_QubitOperator()`;
any optional global objective rescaling is explicit and tracked in the
reported physical energy. Keep zero/Hermiticity checks separate from
coefficient thresholding. Use optimised blocks through
`get_final_state_block()` / `optimal_parameters` and request the supported
`gradient="adjoint"` on noiseless QarpEngine for these examples. Its existing
implementation sums repeated symbol occurrences; no engine change is
needed. Generic shared-symbol finite-difference checks remain mandatory.

### 7. Nonlinear ground-state preparation and degeneracy

Prepare f(theta)**tensor(p) with `RepeatedProductBlock` and existing VQE.
Search the physical repeated-product manifold. In a truncated/discretised
problem its lowest attainable energy can exceed the unrestricted minimum;
an arbitrary eigenvector from eigh(H) need not represent a function solving
the nonlinear DE. Report both energies without equating them.

Verify analytic gradients with shared symbols against an independent central
finite difference of the scalar product-state energy. Test p=2 and p=3
without adding engine-specific changes. Do not assume independently shifting
one repeated occurrence is a valid shift of a shared parameter.

Recover the single-copy factor from the parametrised circuit and its bound
parameters, then recover scale from the supplied physical reference.
Do not reshape an arbitrary lifted ground vector and take elementwise roots.

A Bell-like symmetric entangled state is a required counterexample to the
claim that swap symmetry proves product structure. Even a product-restricted
optimiser can encounter reference-overlap-zero directions or multiple
physical branches. Detect invalid reference overlaps and validate the
recovered DE/data residuals; neither small energy nor optimiser success
alone is a correctness test.

### 8. One combined educational MWE

A single standalone notebook, `examples/algorithms/composite/mwe_gspdes.ipynb`,
contains shared setup, a linear RC charging section, a nonlinear Fisher-KPP
section, and a final comparison. Each example section runs BOTH encodings
with BOTH Hamiltonian types. Keep the two problems clearly separated by
Markdown headings while reusing the same encoding and assembly API.
The mandatory matrix within this one notebook is:

| Example section | Chebyshev H0 | Chebyshev Hb | Grid H0 | Grid Hb |
|---|---|---|---|---|
| Linear RC charging | required | required | required | required |
| Nonlinear Fisher-KPP travelling front | required | required | required | required |

**Linear: RC charging.** Solve u'+u=1 on [0,3], u(0)=beta,
with u(s)=1+(beta-1)*exp(-s). Use three solution qubits and beta=0.2
for the four required cases. Also show beta=0 with Hb in both encodings,
and explain why that zero datum cannot supply H0's reference.
Use the interval grid scheme, including its matching midpoint value map.
Show the source coefficient/vector and nonzero-reference homogenisation.

**Nonlinear: Fisher-KPP.** Solve

    u'' + 5*k*u' + 6*k**2*u*(1-u) = 0,
    u(s) = 1/(1+exp(k*s))**2,

on [-1,1], with boundary values supplied by this exact solution.
Propose k=1 and three qubits per factor for the initial bounded MWE;
this is an explicit easier-resolution benchmark than the research k=2
runs. Use p=2, a sufficiently expanded Chebyshev residual basis and the
central grid scheme on common interior points. Set L=D2+5*k*D1+6*k**2*Q
and A=lift_degree(L,2,reference)-6*k**2*P2. Show the data rows used by
H0 and Hb separately, including the nonzero reference.

Demonstrate a documented continuation L*u-6*k**2*lambda*u**2=0 for
lambda=0,0.1,...,1, warm-starting each bounded VQE run from the preceding
parameters. The lambda=0 problem provides a linear warm start from the
same DE/data. This is a disclosed optimisation strategy, not hidden
multistart or a convergence guarantee. Plan the final residual space ONCE
and keep degree p=2, that output basis/grid and all row weights fixed for
every nonlinear stage, even at lambda=0. Changing dimension/weights when
a coefficient becomes zero changes the optimisation problem. Construct
the one-copy linear warm start separately, with matching declared rows.
Do not initialise with analytic
solution coefficients or fit the analytic answer to produce the result.
Use a seeded real ansatz; show the product circuit and its shared symbols.

For each example, the combined notebook must walk through these steps in
prose and executable cells:

1. State the DE, domain, exact reference function, data and chosen encoding.
2. Show the common API calls, operator shapes and residual-space compatibility.
3. Build each Hamiltonian explicitly before running a small reusable
   within-notebook loop over cases; equations must not be hidden by a
   one-call solver.
4. Show Hermiticity/PSD diagnostics, dimension, rank/nullity where meaningful,
   unrestricted spectrum/degeneracy and normalised gap.
5. Run seeded, bounded existing VQE with a stated ansatz and optimiser.
   Explain the nonlinear restriction and distinguish its result from
   unrestricted eigensolver diagnostics.
6. Recover physical scale and evaluate the base function. For grid outputs
   plot native nodes; label any optional interpolation explicitly.
7. Plot analytic versus recovered solutions for all four cases; label both
   encoding and formulation. Also plot absolute error and report physical
   DE/data residuals and optimiser status.
8. Demonstrate at least one small circuit encoding extraction and
   signed/complex evaluation overlap using the generic blocks/primitives.
   Do not synthesise a large dense lifted unitary merely to run VQE.
9. Include finite numerical assertions against analytic solutions and
   meaningful failure messages. A plot alone is not validation.

Use standard installed openqarp/scientific dependencies, clean-kernel
execution and no imports from the adjacent research checkout. Do not read
cached research results, write result files, download data, require widgets
or edit original research notebooks. Keep the combined example consumer-only: tests
do not import notebook functions.

### 9. Acceptance bounds, extension boundaries and review decisions

For the three-qubit RC example propose spectral maximum error <=2e-3
on 65 physical points and grid error <=2.5e-2 on its eight nodes after VQE.
The independently diagonalised linear matrix solution has stricter
bounds <=1e-3 and <=2e-2 respectively. Its midpoint-grid oracle also
has the closed recurrence stated in the test plan.

For the k=1, three-qubit-per-factor Fisher example propose maximum function
error <=2e-2 at 65 points for Chebyshev and <=5e-2 at native grid nodes,
plus maximum boundary error <=1e-3. Report the recovered nonlinear
physical residual alongside the linear warm start, and quantify
weighted residual norms against a separately computed classical
product-constrained reference. That reference minimises the SAME normalised
product-state energy, using an independently written scalar residual/projection
formula and a stated real unit-sphere parametrisation. Compare raw energies
with E_VQE<=E_reference+1e-6*max(1,abs(E_reference)), alongside the function
and boundary gates. A local classical optimum is a comparison result,
not a certified global lower bound: if VQE improves it, report that fact
and refine the comparison rather than treating negative excess as a proof.
Do not compare to physical least-squares minima of a differently scaled
objective. Likewise, smaller normalised energy does not by itself imply
a monotonically smaller physical residual after rescaling. The matrix
eigenvalue alone is not this reference. Dense manufactured-solution tests supply exact
lifting/Hamiltonian oracles independently of optimisation quality.

These are proposed, unmeasured bounds. Review representation error and
optimiser behaviour during Gate 1; investigate any failure before changing
the contract. Changes after green-light require declared deviations.
Do not relax assertions just to pass.

The common interface, generic block names, Fisher parameters, continuation
schedule and numerical/runtime budgets are explicit proposals for reviewer
agreement, not claims of prior approval. Propose a 900-second clean-kernel
execution budget for the combined notebook (180 seconds for RC, 600 seconds
for Fisher, plus shared setup/plotting overhead), at most 500 optimiser iterations per
linear run/continuation stage and one fixed seed per VQE case. Check these
against the nightly budget before green-light and record any revision.
The complete eight-case coverage is required regardless of bounded runtime
choices; do not conceal failed stages or substitute cached answers.
The 900 seconds is a measured end-to-end runtime budget, not nbmake's
per-cell timeout. The existing nightly command uses --nbmake-timeout=1800;
it discovers this notebook without a workflow edit. Record clean-kernel
wall time and per-case iterations; adjust any budget before Gate 1 if
measured implementation evidence justifies it.

This project's complete implementation includes arbitrary finite polynomial
degree and products of derivatives through the shared API. It does not
claim a general symbolic DE parser, arbitrary nonpolynomial nonlinearity,
mixed-degree nonlinear homogenisation without reference/auxiliary variables,
coupled fields, multidimensional PDEs, general nonuniform/adaptive meshes,
mesh-generation frameworks, specialised sparse oracles, new GSP solvers,
hardware/noise studies or fault-tolerant resource analysis.
The adjacent-subdomain direct-sum/interface support in section 3a is in
scope, including piecewise uniform grids with different local spacings.
These bounded additions do not imply a general mesh/PDE framework.
The remaining items above are extension boundaries, not missing MWE work.

Adjacent Planned work is `qmc_measurement_layouts_plan.md` and
`qsci_plan.md`; shared exports/docs receive only the additions listed
here. Preserve existing unrelated changes.

### 10. Mathematical and convention review (2026-12-02)

This is a pre-implementation design review, not the Gate 2 implementation
conformance workflow and not a Gate 1 approval. Status remains Planned and
the Green-lit header remains empty. The matrix/operator algebra above was
checked against independent calculations, the paper's
[projected formulation](https://arxiv.org/html/2609.26330v1#S2.SS3) and
[nonlinear discussion](https://arxiv.org/html/2609.26330v1#S2.SS5), and the
current local openqarp interfaces.

Corrections made by this review:

- Fix scalar tensor-unit canonicalisation and retain reference/degree
  metadata so lifted terms can actually be combined through the common API.
- Specify physical-domain preservation on residual grids, exact endpoint
  stencils, coefficient compatibility and explicit native callable loading.
- Use the projected-residual Gram construction, stable RHS normalisation,
  relative degeneracy/overlap checks and no implicit absolute LCU cutoff.
- Specify the complete powers-plus-cross nonlinear data helper without
  duplicated reference rows. Prove recovery only on the nonzero-reference
  chart; retain tests for remaining unwanted null-space directions.
- Require repeated-factor extraction to respect deferred symbol operations,
  dagger, local wires and copied child state through the existing hooks.
- Keep continuation dimensions and row weights fixed; separate a local
  constrained comparison from a global ground-state certificate, and
  distinguish an end-to-end runtime budget from nbmake's per-cell timeout.
- Align the protocol's read-only properties and raw/helper signatures with
  the proposed value objects and existing openqarp layering. The new API
  page is discovered by the existing docs/source/api.rst glob; no extra
  documentation-tree or CI workflow edit is needed.

Independent NumPy/SciPy calculations ran in this checkout's venv without
importing qarp or implementing its new API. They used explicit complex
arrays, ordinary Chebyshev polynomial differentiation/multiplication,
finite-difference equations, eigh and classical least_squares/root calls:

| Review check | Observed result | What it establishes |
|---|---|---|
| Complex degree-lifting and linear RHS scale identities | Errors about 3.2e-16 and 3.4e-16 | Reference factors and complex conjugation in the recovery formula are consistent |
| Projector energy identity | Error about 1.5e-14 | Gram-form energy equals the orthogonal-residual norm |
| Expanded projector subtraction on a nearly rank-one large C | Minimum eigenvalue -8; Gram result minimum about 3.5e-16, norm about 0.777 | Direct subtraction is numerically unsuitable; implement the Gram form |
| Reference-zero, boundary-supported trial state | Cross-only Hb energy 0; specified pure-power/cross data energy about 0.99846 | Additional power rows exclude this specific false solution, without proving a general uniqueness claim |
| Eight-coefficient RC spectral matrix solutions | Maximum error <=2.80e-6 across H0/Hb and beta=0.2/0 where applicable | Proposed spectral discretisation bounds are feasible before VQE |
| Eight-node k=1 Fisher central-difference root | Maximum function error about 1.73e-3; DE residual about 2.74e-12 | A branch within the proposed grid accuracy exists |
| Eight-coefficient k=1 Fisher classical continuation, sixteen-coefficient residual, unit weights and canonical three data rows | H0/Hb maximum function errors about 5.47e-4/5.40e-4; boundary errors about 2.12e-4/2.09e-4 | A nonzero-reference spectral branch within the proposed bounds exists |

The Fisher calculations are local feasibility evidence, not a proof of
uniqueness, a certified global optimum, or VQE convergence. They do not
validate ansatz expressivity, circuit synthesis, shared-parameter gradients,
complete notebook runtime, library coverage, or future implementation tests.
Those remain required implementation checks. Likewise, reported gaps are
properties of each chosen finite representation and weighting; they are
not an encoding-independent measure of preparation difficulty.

### 11. Review of projection, direct sums and custom matrices (2026-12-02)

This second review checks section 3a before implementation. It preserves
the prior algebra, the single MWE and the unapproved plan status.
The current conventions still require one public qualified numerical
surface, existing SimpleBlock/CompositeBlockBase inheritance, LSB matrices,
canonical symbol binding, phase-exact controlled circuits and independent
oracles. These additions need no convention, engine, C++ or CI edit.

Corrections from this review:

- Define cumulative projection provenance and a coupled root operator/RHS.
  Full residuals cannot be reconstructed by inverting a rank-deficient P.
  A zero projected DE source is checked for Hb eligibility only after data
  augmentation. Distinguish projected H0/Hb objectives from projecting H.
- Use one canonical direct-sum space factory across the adapter and helpers,
  with leaf ordering, independent input/output offsets and display-only
  labels. Keep tensor and direct-sum spaces distinct even for equal sizes.
- Specify shared positive-x derivatives and left-minus-right interface signs,
  one-sided grid traces, per-vector offsets and one global circuit LCU norm.
  Do not infer nonlinear/reference metadata from a local block diagonal.
- Require complete and consistent custom degree/base/reference declarations;
  validate exact semantic input spaces, not just dimensions. Distinguish
  a residual constraint B from a Hamiltonian penalty K to avoid adding K**2.
- Add Airy convergence/accuracy gates and tolerance-defined rank/gap reporting.
  A near-zero projected residual and a small energy are insufficient
  physical correctness checks.

Independent checks used NumPy/SciPy in the local venv without importing qarp
or implementing the new API. Airy reference values and derivatives came
from [SciPy.special.airy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.airy.html).
Wall values used the analytic piecewise resistance formula in the test plan.

| Review check | Observed result | Consequence |
|---|---|---|
| Complex two-stage projection and spectral weight conversion, including reordered selected indices | Both algebraic errors zero in the chosen fixtures | Carry the original pair and cumulative P2@P1; convert with w_source/w_target |
| Airy N=16, domain [-6,3], first N-2 DE rows, original basis weights | H0/Hb max function error about 0.03590; selected DE norm <=3.5e-11; full coefficient DE norm about 0.03394 | Test full/selected residuals separately and permit the measured finite-basis error |
| Airy N=32, same construction | H0/Hb reconstruction errors about 1.41e-7/2.43e-8; direct projected linear solve error about 5.30e-11 | Require convergence and physical error bounds; distinguish Hamiltonian conditioning from basis approximation |
| Airy N=32 spectral scale | norm(H) about 4.37e7; smallest positive eigenvalue about 6.84e-4 (Hb) | Default rtol=1e-9 merges this gap; report actual tolerance and use explicit rtol=1e-12 in the regression |
| Composite wall, interface 0.4, k_L=1, k_R=10, four entries per local part | Function/interface errors <3e-11 across H0/Hb with Chebyshev/Chebyshev, grid/grid and Chebyshev/grid; flux error <9e-13 | Analytic piecewise linear regression supports the common direct-sum workflow |
| Global direct-sum products with distinct complex factors, p=2 and p=3 | Product errors <2.6e-16; cross-subdomain basis columns map exactly to zero | Use local products after tensor restrictions, not a block diagonal with the wrong tensor input |
| Custom five-point derivative of a complex quartic/cubic polynomial | Error about 7.1e-16 | Independent polynomial oracle for the custom-matrix example |
| B=[1,2], state [1,0], K=B-dagger-B | Correct residual/direct-K energy 1; treating K as a residual gives 5 | Keep residual and penalty semantics explicit |

An additional exact analytic fixture is root A=I, b=(0,1), P=[1,0] and
data row [0,1] with value 2. The projected DE source is zero, but augmented
C=I, c=(0,2) gives Hb=diag(1,0) and recovered u=(0,2). Its selected
DE residual is zero while the discarded full residual is nonzero. This
fixture must pass assembly and demonstrate both diagnostics; it must not
be reported as a solution of the original unprojected system.

The calculations validate algebra and example feasibility, not the future
FunctionSpace implementation, circuit construction, VQE convergence,
new registry conformance or notebook runtime. No implementation tests or
human design approval are claimed. A numerical rank/multiplicity at a
declared tolerance is not a proof of algebraic uniqueness.

## API sketch

The following is the proposed public shape. Array means a NumPy array.
All numerical symbols live only under the qualified de namespace.
Internals can share helpers; the public contract is encoding independent.

```python
from qarp.operators import differential_equations as de
from qarp.blocks import (
    FunctionOperatorBlock, DerivativeBlock, MultiplierBlock,
    ProductBlock, EvaluationStateBlock, RepeatedProductBlock,
)

# Structural protocol implemented by both built-in encodings.
from typing import Protocol

class FunctionEncoding(Protocol):
    @property
    def space(self) -> de.FunctionSpace: ...
    @property
    def domain(self) -> tuple[float, float]: ...
    def identity(self, *, output=None) -> de.FunctionOperator: ...
    def derivative(self, order=1, *, output=None) -> de.FunctionOperator: ...
    def multiplier(self, coefficient, *, output=None) -> de.FunctionOperator: ...
    def product(self, derivative_orders=(0, 0), *, coefficient=1.0,
                output=None) -> de.FunctionOperator: ...
    def evaluation(self, x, *, order=0, side=None) -> de.FunctionOperator: ...
    def encode(self, function, *, method="native") -> de.FunctionVector: ...
    def evaluate(self, vector, points, *, order=0,
                 interpolation=None, side=None) -> Array: ...
    def residual_encoding(self, terms) -> "FunctionEncoding": ...

de.ChebyshevEncoding(n_qubits=3, domain=(0.0, 3.0))
de.chebyshev_coefficients(coefficients, *, n_qubits, domain)
# Exact loading of ordinary Chebyshev coefficients in xi into a weighted
# FunctionVector; the output register size is explicit, with no normalisation.
de.GridEncoding(n_qubits=3, domain=(0.0, 3.0), stencil="interval")
de.GridEncoding.from_points(points, *, domain=None, stencil="central")
# from_points can also describe non-power-of-two residual spaces.
de.DirectSumEncoding(parts, *, labels=None)
# readonly .parts, .offsets, .interfaces; same common encoding methods
# combined.restriction(part_index) -> FunctionOperator
# Chebyshev-only explicit coefficient projection, preserving target weights:
# output.coefficient_projection(rows, *, target_basis=None) -> FunctionOperator

de.PolynomialTerm(derivative_orders=(0,), coefficient=1.0)
de.ReferenceCondition(row=encoding.evaluation(x_ref), value=u_ref)
de.FunctionOperator.from_matrix(
    matrix, *, input_space, output_space, description="",
    degree=None, base_space=None, reference=None
) -> de.FunctionOperator
de.FunctionVector(values, space=space)  # copies physical values without normalising
de.project_residual(
    operator, rhs=None, *, rows=None, projection=None
) -> tuple[de.FunctionOperator, de.FunctionVector]
# A_projected.projection: de.ResidualProjection | None
# ResidualProjection owns root operator/RHS, cumulative map, optional row indices.
de.direct_sum_space(*spaces) -> de.FunctionSpace
de.direct_sum_vectors(*vectors) -> de.FunctionVector
de.direct_sum_operators(*operators) -> de.FunctionOperator
de.interface_condition(encoding, x, *, order=0,
                       left_weight=1.0, right_weight=1.0) -> de.FunctionOperator
de.scalar_space() -> de.FunctionSpace
de.tensor_space(*spaces) -> de.FunctionSpace
de.tensor_operators(*operators) -> de.FunctionOperator
# Embed via old_output.identity(output=new_output) @ operator, so the
# encoding supplies its own exact embedding; no generic encoding switch.
de.lift_degree(operator, *, degree, reference) -> de.FunctionOperator
de.assemble_polynomial_terms(encoding, terms, *, output=None,
                             degree=None, reference=None) -> de.FunctionOperator
de.homogenise_source(operator, source, *, reference) -> de.FunctionOperator
de.relative_condition(row, value, *, reference) -> de.FunctionOperator
de.lift_constraints(rows, *, copies, average=True) -> tuple
de.lift_data_conditions(conditions, *, degree, reference) -> tuple
de.tensor_data_condition(conditions) -> tuple
de.augment_system(operator, rhs, conditions=(), *,
                  row_weights=None, reference=None) -> de.AugmentedSystem

de.homogeneous_hamiltonian(operator, *, constraints=(),
                           de_weight=1.0, constraint_weights=None) -> Array
de.projected_rhs_hamiltonian(system: de.AugmentedSystem) -> Array
de.homogeneous_hamiltonian_matrix(A, *, constraints=(), de_weight=1.0,
                                  constraint_weights=None) -> Array
de.projected_rhs_hamiltonian_matrix(C, rhs) -> Array
de.swap_symmetry_penalty(space, *, copies, pairs=None) -> Array
de.system_diagnostics(system, *, atol=0.0, rtol=1e-9) -> de.SystemDiagnostics
de.ground_state_spectrum(H, *, atol=0.0, rtol=1e-9) -> de.GroundStateSpectrum
de.scale_from_reference(base_state, reference, *, atol=1e-12) -> de.FunctionVector
de.scale_from_rhs(base_state, system, *, atol=1e-12) -> de.FunctionVector
de.residual_diagnostics(solution, *, terms, source, conditions,
                        projection: de.ResidualProjection | None = None
) -> dict  # distinguish full/projected DE residuals from stored provenance
de.product_state_diagnostics(lifted_state, base_state, *, copies) -> dict
de.function_error(values, exact_values) -> dict

# Common circuit constructors; each supports target_qubits and name.
FunctionOperatorBlock(operator, *, target_qubits=None, name="FunctionOperator")
DerivativeBlock(encoding, order=1, *, output=None,
                target_qubits=None, name="Derivative")
MultiplierBlock(encoding, coefficient, *, output=None,
                target_qubits=None, name="Multiplier")
ProductBlock(encoding, derivative_orders=(0, 0), *, coefficient=1.0,
             output=None, target_qubits=None, name="Product")
EvaluationStateBlock(encoding, x, *, order=0, side=None,
                     target_qubits=None, name="EvaluationState")
RepeatedProductBlock(base, copies, *, target_qubits=None, name="RepeatedProduct")
# repeated.factor_block(parameters: Mapping[Symbol | str, float] | None = None) -> QarpBlock
# returns a separately bound single-copy state-preparation block.
```

For clarity, callable interpolation and exact ordinary-Chebyshev coefficient
loading are distinct documented operations. `chebyshev_coefficients` takes
an explicit output register size and rejects insufficient capacity;
do not infer physical domain or normalise physical coefficients.

The linear residual calls themselves are identical across encodings:

```python
terms = [
    de.PolynomialTerm(derivative_orders=(1,)),
    de.PolynomialTerm(derivative_orders=(0,)),
]
out = encoding.residual_encoding(terms)
A = de.assemble_polynomial_terms(encoding, terms, output=out)
source = out.encode(lambda s: 1.0)
ref = de.ReferenceCondition(row=encoding.evaluation(0.0), value=0.2)
H0 = de.homogeneous_hamiltonian(
    de.homogenise_source(A, source, reference=ref)
)
system = de.augment_system(A, source, conditions=[(ref.row, ref.value)])
Hb = de.projected_rhs_hamiltonian(system)
```

For the nonlinear counterpart the common assembly changes only the terms,
reference and copies, rather than branching on the encoding:

```python
terms = [
    de.PolynomialTerm(derivative_orders=(2,)),
    de.PolynomialTerm(derivative_orders=(1,), coefficient=5*k),
    de.PolynomialTerm(derivative_orders=(0,), coefficient=6*k*k),
    de.PolynomialTerm(derivative_orders=(0, 0), coefficient=-6*k*k),
]
out = encoding.residual_encoding(terms)
A = de.assemble_polynomial_terms(encoding, terms, output=out,
                                  degree=2, reference=ref)
B = de.relative_condition(encoding.evaluation(s_right), u_right, reference=ref)
H0 = de.homogeneous_hamiltonian(
    A, constraints=de.lift_constraints([B], copies=2, average=True)
)
data = de.lift_data_conditions(
    [(ref.row, ref.value), (encoding.evaluation(s_right), u_right)],
    degree=2, reference=ref,
)
system = de.augment_system(
    A, out.encode(lambda s: 0.0), conditions=data, reference=ref
)
Hb = de.projected_rhs_hamiltonian(system)
product_ansatz = RepeatedProductBlock(base_ansatz, copies=2)
```

The additional assembly routes use the same downstream builders. For Airy,
after building the complete residual in output, preserve the original
solution-basis weights while retaining the first N-2 DE rows:

```python
P = output.coefficient_projection(range(N - 2), target_basis=encoding)
A_selected, rhs_selected = de.project_residual(A, rhs, projection=P)
# Add the original value/derivative conditions after this projection.
```

For two adjacent local encodings, build interface rows in the global
concatenated solution space:

```python
whole = de.DirectSumEncoding([left_encoding, right_encoding])
left_D2 = left_encoding.derivative(2, output=left_residual)
right_D2 = right_encoding.derivative(2, output=right_residual)
A_wall = de.direct_sum_operators(left_D2, right_D2)
continuity = de.interface_condition(whole, x_interface)
flux = de.interface_condition(
    whole, x_interface, order=1, left_weight=k_left, right_weight=k_right
)
# H0: use continuity/flux as zero constraints plus endpoint relative data.
# Hb: augment A_wall and its source with interface and endpoint data rows.
# A custom matrix uses FunctionOperator.from_matrix and the same builders.
```

Exact names/record typing are to be confirmed at Gate 1. Keep this sketch
and the implementation in agreement; do not silently replace the common API
with independent Chebyshev and amplitude helper families.

## Test plan

Independent oracles are mandatory. Construct all qarpx-backed objects
inside test functions or callable factories, not at module scope or in
parametrisation values. Property tests are additional coverage, not
numerical oracles; preserve incident regressions when generalising.

| Behaviour | Independent oracle | Location |
|---|---|---|
| Scalar tensor units and lifted reference identity | Hand-derived tensor(T,r) has the same output function space as T; distinguish scalar space from a one-point grid and reject mismatched references | `tests/test_operators/test_de_contracts.py` |
| Explicit selection/projection transforms operator and source together | Handwritten nonorthogonal complex P, A and b; compare P@(A@u-b), retain selected order and unchanged solution/reference/degree metadata; boundary rows stay separate | `tests/test_operators/test_de_projection.py` |
| Chebyshev selected coefficients retain declared weights | Analytic Tj*Tk identity and ordinary coefficients in two weighted basis sizes; diagonal conversion w_source/w_target; selecting six of eight rows never creates six-function weights | same |
| Projection validation and discarded-residual diagnostics | Hand-built vector with retained entries zero and discarded entries nonzero; reject conflicting rows/projection, duplicates, invalid indices and incompatible spaces | same |
| Projection chains and nonzero augmented RHS after a zero projected source | Hand-computed complex P2@P1, root A/b and a nonzero data row; full diagnostics retain discarded entries and Hb is formed only after complete augmentation | `tests/test_operators/test_de_projection.py` |
| Direct-sum canonical spaces compose across helpers | Independent ordered leaf signatures and cumulative dimensions; nested/flat inputs agree, one-part/scalar tags stay distinct and block helper input equals DirectSumEncoding.space | `tests/test_operators/test_de_direct_sum.py` |
| Direct sum and tensor product remain distinct | Explicit concatenated vectors, block-diagonal matrices and dimensions; verify offsets, scalar direct sums and unequal part sizes without local renormalisation | `tests/test_operators/test_de_direct_sum.py` |
| Subdomain operations and one-sided interface traces | Piecewise linear/quadratic functions on adjacent unequal-length intervals; analytic local derivatives, value jumps and weighted derivative/flux jumps, including mixed local bases | same |
| Direct-sum nonlinear products use one global scale | Independently expanded piecewise polynomial products for p=2,3; cross-subdomain basis columns map to zero; complex unequal local amplitudes survive global reference recovery | same |
| Composite validation and full protocol delegation | Reject overlaps/gaps/ambiguous interface traces; preserve duplicate endpoint coordinates; compose local projections without pretending a tensor space is a direct sum | same |
| Direct-sum context and circuit normalisation | Unequal local derivative dimensions and independent block scales; physical block diagonal before one global LCU, with no invented global nonlinear/reference context | `tests/test_operators/test_de_direct_sum.py`, `tests/test_blocks/test_primitives/test_differential_operator_blocks.py` |
| Custom metadata validation and penalty meaning | Equal-dimensional tensor/direct-sum mismatch and inconsistent degree/reference declarations fail; for B=[1,2] and state [1,0], B-dagger-B energy is 1 but re-squared penalty energy is 5 | `tests/test_operators/test_de_contracts.py`, `tests/test_operators/test_de_assembly.py` |
| Custom matrix construction, validation and interoperability | Handwritten five-point first derivative [1,-8,0,8,-1]/(12*h), analytic polynomial derivatives and LSB basis actions; caller mutation cannot change the operator | `tests/test_operators/test_de_contracts.py` |
| Airy projected-system compatibility | SciPy.special.airy values/derivative and retained coefficient equations; N=16 max error <=0.05 and N=32 <=1e-4 on 65 points for H0/Hb, full residual reported separately, explicit basis-weight conversion | `tests/test_algorithms/test_composite/test_gsp_des_existing_problems.py` |
| Composite-wall compatibility in both encodings/formulations | Analytic piecewise linear u(x)=1-R(x)/R_total, R=x/k_L on the left and x_interface/k_L+(x-x_interface)/k_R on the right; verify equal temperature and k*u' traces and both endpoint data to <=1e-8 for both primitive families and mixed parts | same |
| New numerical assembly works with the general circuit adapter | Tiny handwritten selected/block-diagonal/custom maps and a one-sided interface row; phase-exact encoded submatrix and evaluation overlap, not only a matrix round trip | `tests/test_blocks/test_primitives/test_differential_operator_blocks.py`, `tests/test_blocks/test_state_preparation/test_evaluation_state_block.py` |
| Shared API and semantic compatibility | Same small analytic f(x)=2+3x in both encodings; incompatible domains/weights/row points rejected even for equal-shaped matrices | `tests/test_operators/test_de_contracts.py` |
| Third encoding extension without concrete-type branches | Test-only two/three-dimensional monomial representation, with hand-derived derivative, product, constant and evaluation maps; run common assembly and wrappers | same |
| Owned arrays, type/shape/order/finite validation | Explicit protocol preconditions and independently mutated caller arrays; all unsupported requests fail clearly | contracts and encoding tests |
| Weighted basis, constants and mapped-domain evaluation | Hand-derived T0, T1, T2 and weights; constant coefficients sqrt(N) at degree zero | `tests/test_operators/test_de_encodings.py` |
| Chebyshev derivatives and zero/high orders | Analytic derivatives of 1,x,x**2,x**3 on a nonstandard domain; independent NumPy ordinary-coefficient differentiation | same |
| Known multiplication and degree growth | Chebyshev product identity and independently evaluated complex polynomials; expanded output weights checked by hand | same |
| Products of two/three unknown functions and mixed derivatives | Direct analytic f*g, f**3, f'*g and f''*g'; distinct input factors, independently constructed coefficients | same |
| Embedding and residual-space selection | Hand-derived weight ratios; maximal polynomial degrees and known midpoint/interior locations | same |
| Interval and central derivative/value maps | Written two/three-point stencils and analytic polynomial values/derivatives; verify midpoint product is (Qf)*(Qg), including a case that differs from Q(f*g) | same |
| Grid product selection and tensor order | Explicit asymmetric basis input indices for p=2,3 and pointwise products of analytic nodal functions; factor 0 is low bits | same |
| Endpoint derivative evaluation and explicit interpolation | Analytic linear/quadratic functions, handwritten second-order one-sided weights, and piecewise-linear off-grid values | same |
| Source loading records approximation and does not normalise | Exact constant/low-degree polynomial vectors, plus explicit callable interpolation reference from NumPy | same |
| Polynomial lifting preserves physical units and scale | Nonunit-norm u=2+x and u=1+x+x**2 with known DE residuals; normalise u and apply independent complex phase factors; derive eta**p relation analytically | `tests/test_operators/test_de_assembly.py` |
| Relative conditions, degree-zero sources and lifted data keep signs | Analytic value/derivative data on sign-changing polynomials; pure-power plus cross/reference rows distinguish opposite relative signs and reject a reference-zero boundary-only false solution | same |
| Augmentation/row weights and both Hamiltonians | Hand-computed complex small systems and scalar squared-residual/projector formulas; weight both C and c | same |
| Stable Hb and RHS-unit invariance | Large nearly rank-one C with hand-computable orthogonal residual; compare against residual Gram/extended-precision scalar projection, not expanded subtraction; scale c by 1e-20 and 1e20 | `tests/test_operators/test_de_assembly.py` |
| H0/Hb positivity, invalid RHS and null-space behaviour | Explicit rank-one/injective systems with known kernels and energies; source/reference-zero errors | same |
| Symmetry penalty is only a necessary condition | Analytic SWAP matrices: repeated products and a symmetric entangled Bell vector both have zero penalty | same |
| Scale recovery with arbitrary norm/complex phase | Known physical polynomial coefficients and closed-form least-squares scalars; zero reference overlap fails; lifted pth-root recovery is refused | `tests/test_operators/test_de_recovery.py` |
| Degeneracy, absent gap, system rank and error/residual metrics | Diagonal spectra [0,0,2,5], all-equal/zero matrices, simple rank-deficient systems and hand-calculated residual arrays | same |
| General/derivative/multiplier/product encodings, padding, remaps and idempotent build | Independently handwritten tiny maps, phase-exact zero-ancilla block extraction, and analytic LSB basis actions; p=2,3 rectangular products | `tests/test_blocks/test_primitives/test_differential_operator_blocks.py` |
| Controlled encodings and one consumer | Analytic controlled-unitary placement and Hadamard-test transition amplitude for a hand-derived matrix entry/lambda_norm | same |
| Tiny nonzero and singleton operator encodings | Hand-derived 1e-20-scaled map and a scalar map padded to two dimensions; retained amplitude ratios/physical lambda are correct with no absolute LCU cutoff | `tests/test_blocks/test_primitives/test_differential_operator_blocks.py` |
| Evaluation feature normalisation, derivative features and phase | Explicit low-degree feature/evaluation rows and analytic complex polynomial overlaps; test controlled state column exactly | `tests/test_blocks/test_state_preparation/test_evaluation_state_block.py` |
| Repeated product state, shared symbols and bound factor retrieval | Analytic tensor product of a one-qubit Ry/Rz state for p=2,3; compare amplitudes and one-copy factor exactly, independent of wrapper output | `tests/test_blocks/test_state_preparation/test_repeated_product_block.py` |
| Factor lifecycle after lazy transforms | Analytic one-qubit unitary/prepared column after adversarial rename, partial/full bind, dagger, deepcopy and target remap; caller base remains unchanged | `tests/test_blocks/test_state_preparation/test_repeated_product_block.py` |
| Shared-parameter gradients are gradients of the full objective | Independent scalar finite differences of hand-derived small product-state energies with each symbol appearing in multiple copies | same |
| Generic symbols/known-state completeness | Existing canonical tuple and declaration contracts with new factories/exclusions and a mathematical evaluation-state oracle | `tests/strategies.py`, `tests/test_blocks/test_state_preparation/test_prepares_known_state.py` |
| Linear RC grid solution is the stated discretisation | Closed recurrence u_j=1+(beta-1)*rho**j, rho=(1-h/2)/(1+h/2); analytic exponential for physical error | `tests/test_algorithms/test_composite/test_gsp_des_linear.py` |
| Both RC encodings/formulations and beta=0 Hb recover the solution | Analytic RC function at the specified points, plus independent diagonalisation for optimiser excess-energy diagnostics | same |
| Exact nonlinear manufactured problems in both encodings and both formulations | u=2+x with u'*u+u**2=6+5*x+x**2; and u=x on [-1,1] with u**2=x**2 and signed endpoint data. The cubic oracle u'*u**2+u**3=12+16*x+7*x**2+x**3 for u=2+x | `tests/test_algorithms/test_composite/test_gsp_des_nonlinear.py` |
| Lifted unrestricted eigensolver output is not a solution oracle | A hand-constructed entangled zero-residual state and product-constrained energy landscape with known physical root; no arbitrary lifted vector is decoded | same |
| Fisher-KPP reconstruction in all four cases | u=1/(1+exp(k*s))**2 and its analytically differentiated DE/data; separate classical product-constrained reference, not lifted eigh alone | same |
| Deterministic finite convergence and all eight MWE cases | Analytic functions, stated acceptance bounds, physical DE/data residuals and disclosed continuation; all four combinations in each example section execute | `examples/algorithms/composite/mwe_gspdes.ipynb` and corresponding end-to-end tests |

Ordinary library tests cover all polynomial degrees at small dimensions,
including p=3; the combined MWE covers p=1 and p=2. Use small manufactured exact
problems for fast nonlinear VQE regressions. Larger continuation runs may
be marked slow with an already registered marker, but the full small
combined walkthrough remains nightly nbmake surface.

Required checks after implementation: focused new suites; existing
block-encoding, known-state, symbols and relevant VQE/gradient suites;
repository-required pytest, ruff and mypy; documentation build;
clean-kernel execution of `mwe_gspdes.ipynb`. Use this checkout's own editable
venv and the prescribed notebook rebuild environment. Keep the coverage
floor unchanged and achieve >=80% changed-line coverage. No C++ rebuild
or engine change is expected; if needed, declare a scope deviation.

Validation must report actual implementation results and resource/runtime
observations. The independent mathematical review calculations in Design
sections 10 and 11 are not library tests, VQE runs, or design approvals.
Section 10 predates the section 3a additions; section 11 records independent
algebra/discretisation checks of those additions. The new API and circuit
implementation tests remain requirements, not completed checks.

## Phases

All phases remain on `feature/GSP-DEs` and in one contribution/PR.
Each is a reviewable increment; date completed items. No implementation
phase starts before the repository's Gate 1.

### Phase 1 - Agree the complete design

- [ ] Review the revised scope, encoding protocol, generic block API and tensor convention.
- [ ] Confirm projection provenance/normalisations, canonical direct-sum/interface semantics and custom degree/reference validation; retain one MWE.
- [ ] Settle nonlinear lifting/data/scale contracts and independently check manufactured oracles.
- [ ] Confirm example parameters, acceptance bounds, classical constrained-reference comparison and the bounded combined-notebook budget.
- [ ] Open/update the same Draft PR with this complete plan and Planned PR template.
- [ ] Reviewer posts `Green-lit at <sha>`; record date and plan blob in the
      header and set Status to In progress in one commit.

### Phase 2 - Implement common records and encoding contracts

- [ ] Add the public façade, private records/protocol and semantic compatibility checks.
- [ ] Implement both encodings' value maps, derivative, multiplier and evaluation methods.
- [ ] Implement represented sources, embedding and explicit callable-loading semantics.
- [ ] Add the owned custom-matrix constructor and scalar/direct-sum/tensor space checks.
- [ ] Add explicit residual projection, coupled source transformation, cumulative provenance and coefficient-weight conversion.
- [ ] Implement DirectSumEncoding delegation, canonical restrictions/block assembly and positive-x one-sided interface conditions.
- [ ] Prove generic assembly accepts a test-only additional encoding.
- [ ] Add independent linear operator oracles and API documentation.

### Phase 3 - Implement nonlinear products and degree lifting

- [ ] Implement arbitrary finite-degree product maps, derivative factors and tensor ordering.
- [ ] Implement residual-space planning with no hidden degree truncation or grid row mismatch.
- [ ] Implement reference homogenisation, source lifting, relative/lifted/tensor data and constraint helpers.
- [ ] Add nonunit-scale, complex-phase, mixed-degree and sign-changing manufactured oracles.
- [ ] Verify global direct-sum products/scale, zero cross-subdomain products and projection metadata through degree lifting.

### Phase 4 - Implement Hamiltonian and recovery utilities

- [ ] Add metadata-checked and raw-array H0/Hb helpers and weighted system augmentation.
- [ ] Add linear/unrestricted diagnostics, spectrum, physical residuals and function errors.
- [ ] Add safe one-copy scale recovery and explicitly reject ambiguous lifted recovery.
- [ ] Add optional swap penalty and product-state diagnostics with counterexamples.
- [ ] Verify exact manufactured linear/nonlinear physical states against both formulations.
- [ ] Add independent Airy two-resolution and composite-wall H0/Hb regressions, including mixed parts, with full/projected diagnostics and explicit numerical rank/gap tolerances.
- [ ] Validate custom residual versus direct Hamiltonian penalty use and reject incompatible degree/reference declarations.

### Phase 5 - Implement and verify circuit blocks

- [ ] Add shared operator encoding adapter and the encoding-independent convenience blocks.
- [ ] Add evaluation-state and shared-parameter repeated-product preparation blocks.
- [ ] Publish exports and update symbol/known-state conformance registries.
- [ ] Verify exact amplitudes, normalisation, padding, target remapping and control.
- [ ] Verify repeated shared-symbol gradients and one-copy bound-state retrieval.
- [ ] Document dense synthesis cost and mathematical versus circuit normalisation.
- [ ] Exercise projected, direct-sum and custom maps through the existing general adapter; test one-sided evaluation and padding metadata.

### Phase 6 - Deliver the combined linear and nonlinear walkthrough

- [ ] Create `mwe_gspdes.ipynb` with shared setup and clearly headed linear/nonlinear sections.
- [ ] Add the RC section with all four cases plus zero-reference Hb examples.
- [ ] Add the Fisher-KPP section with all four cases, explicit lifting and disclosed continuation.
- [ ] Explain operators, conditions, both Hamiltonians, ground-state preparation, scale recovery and results for each problem.
- [ ] Plot analytic/recovered functions and errors, and report physical residuals and diagnostics.
- [ ] Add deterministic end-to-end regressions, clean-kernel checks and numerical assertions.
- [ ] Demonstrate generic circuit extraction and signed/complex overlap consumers at bounded sizes, including the custom-matrix route.
- [ ] Document Airy projection and wall/interface assembly in the library pages; keep RC/Fisher as the only two main MWE problems.

### Phase 7 - Complete project validation and review

- [ ] Run required tests, lint, types, docs and the combined nbmake example; record actual results.
- [ ] Check changed-line coverage and runtime budgets without lowering gates.
- [ ] Audit the full eight-case example matrix, new-encoding extension seam and scope completeness.
- [ ] Confirm the projection, direct-sum/interface and custom-matrix routes preserve existing assembly flexibility without a second notebook.
- [ ] Declare deviations against the green-lit blob, fold them back into this file and date phases.
- [ ] Follow Gate 2 in the same PR, including the repository's status/checklist requirements,
      before marking ready. No second implementation PR is planned.

## Deviations log

- 2026-12-02: At the user's request, expanded the unapproved linear-only draft
  to the complete project: a common extensible encoding API, generic circuit
  blocks, nonlinear products/lifting, supporting utilities and two worked examples,
  each covering both encodings and Hamiltonian forms. The historic plan
  filename/index entry is retained. This is a pre-green-light scope revision,
  not a deviation from an approved plan. No implementation or approval claimed.
- 2026-12-02: At the user's request, consolidate the linear and nonlinear
  examples into one `examples/algorithms/composite/mwe_gspdes.ipynb`, following
  the existing `mwe_*.ipynb` naming style (including `mwe_dosqpe.ipynb`).
  Retain all eight required encoding/Hamiltonian cases in the two sections;
  update scope, walkthrough requirements, validation and execution budget.
- 2026-12-02: Pre-implementation mathematical/convention review corrected
  tensor/scalar-space and reference metadata contracts, residual-domain and
  stencil details, stable projector construction, small-map LCU handling,
  nonlinear data generation, deferred factor lifecycle and comparison/runtime
  semantics. Added independent review evidence in Design section 10.
  No implementation or design approval is claimed.
- 2026-12-02: At the user's request, added explicit residual restriction/
  projection, bounded subdomain/direct-sum assembly with interface conditions,
  and the supported custom-matrix constructor. Expanded file scope, API,
  independent oracles and phase tasks; removed domain decomposition as a
  blanket exclusion while retaining general mesh/PDE exclusions. Airy and
  wall coverage is through regressions/docs. The only new notebook remains
  mwe_gspdes.ipynb with the RC/Fisher eight-case matrix. No approval claimed.
- 2026-12-02: Second pre-implementation review checked the three additions
  with independent projection, Airy, composite-wall, tensor-product and
  custom-stencil calculations. Fixed projection provenance/RHS semantics,
  canonical direct-sum spaces and context/normalisation rules, positive-x
  interface signs, custom metadata and penalty validation. Added measured
  Airy/wall accuracy gates and tolerance-aware diagnostic requirements;
  recorded evidence in Design section 11. Status remains Planned.
