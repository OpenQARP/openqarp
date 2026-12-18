Toolkits
========

A toolkit is the classical side of one application domain.  It states a problem
in that domain's terms, turns it into the objects the rest of ``qarp`` takes
(operators, matrices, vectors, blocks), and reads results back.  Each toolkit is
one package, ``qarp.toolkits.<name>``.

This page is for contributors who add a toolkit.  The rules are §15 of the conventions
(``docs/contracts/qarp_conventions.md``), where *core* means every part of
``qarp`` except ``qarp.toolkits``.

Toolkit, core or extension
--------------------------

- **A toolkit** is maintained by the OpenQARP maintainers and released with
  ``qarp``.
- **An extension** is a package outside the repository.  Domain code that someone
  else maintains, or that needs its own licence or release cycle, is an extension;
  see :doc:`extensions`.
- **Core** is the rest of ``qarp``.  Code that two toolkits need goes to the core
  package whose subject it fits.  Until a second toolkit needs it, a helper that is
  not specific to the domain, such as a linear algebra routine, stays in the toolkit.

Some domain code is core.  :mod:`qarp.graphs` and the chemistry namespaces of
:mod:`qarp.operators` (``models``, ``integrals``, ``ucc``, ``onv`` and ``pyscf``)
are released under those paths, and core builds on most of them.  A new function on
graphs, occupation-number vectors, integrals or excitations goes there.  A new
application, or a new way to state a problem, is a toolkit, even when it produces a
graph or an operator.

Moving released code from a toolkit into core changes its import path, which is a
breaking change (``RELEASING.md``, *Versioning*).  Code known to be shared goes to
core before its first release.

Imports
-------

- Core never imports a toolkit.
- A toolkit never imports another toolkit, ``qarp.toolkits`` itself, or ``qarpx``.
- A toolkit imports core through public paths only: a name in the package's
  ``__all__``, or a name that a public module without one defines.  The exception is
  ``qarp._lazy``, for a name that needs an optional extra.

These rules include imports inside a function, under ``TYPE_CHECKING`` and by a string
that names the module, and ``from qarp import *``.

The type of any block is ``qarp.blocks.AnyBlock``, or ``qarp.blocks.QarpBlock``
where the code reads Python-only members such as ``.symbols``.  ``Param``,
``Command`` and ``GateType`` are in ``qarpx`` only.  A toolkit that needs one of
them first adds the export to a core package.

Where each kind of code goes
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Code
     - Place
   * - Discretisation, assembly, problem builders, encodings, datasets, losses,
       result recovery, diagnostics
     - the toolkit
   * - A function that builds a core block from the toolkit's objects
     - the toolkit
   * - A plain class that holds state and calls core algorithms, engines or
       optimizers, such as a classifier with ``fit`` and ``predict``
     - the toolkit
   * - A block that needs its own class
     - ``qarp.blocks``
   * - A block builder that is not specific to the domain
     - ``qarp.blocks`` or ``qarp.factories``
   * - A new algorithm, optimizer, engine, mapping or grouping strategy
     - the core package that has its base class, or an extension

The only core classes a toolkit may subclass are the exception classes of
:mod:`qarp.errors`.

A block needs its own class when it overrides ``structure()`` or
``classical_action()``, when it declares a known state of its own with
``prepares_known_state``, or when it carries a method or state that must follow the
block's symbol operations.  A nicer name or stored metadata is not a reason.  A
function that returns a core state block, such as
:class:`~qarp.blocks.SynthesizedStateBlock`, keeps that block's declaration and needs
no class.

Builder functions
-----------------

A toolkit's circuits are instances of core block classes, returned by functions.
Engines, plotting and ``ControlledBlock`` treat them like any other block.

A core block holds only what its own class stores.  When the caller also needs a
norm, a scale, the unpadded dimensions or the wires, the function returns a small
record, such as a frozen dataclass, with the block in it.  Wires in the record are
the block's own, before ``target_qubits`` places it.  For example,
:class:`~qarp.blocks.SynthesizedStateBlock` normalises its input, so a builder that
prepares a row of values returns the block and the norm of the row.

Passing a toolkit's problem to core
-----------------------------------

A core class never takes a toolkit's type.  It takes arrays, operators, blocks,
callables, or a ``typing.Protocol`` declared in core.  Every type in the signatures of
such a Protocol is a core, NumPy, SymPy or standard-library type, and the core class
uses every member of it.  The toolkit's class satisfies the Protocol by its structure,
without inheriting from it.  Protocols that only the toolkit uses are declared in the
toolkit, with any types.

Adding a toolkit
----------------

A toolkit starts as a plan in ``docs/contributions/``, and the green-light on that plan
accepts the domain.

A toolkit is a package, flat by default, whose submodules start with an underscore.
Its ``__all__`` is public API from its first release, with no provisional status.
Besides the package, it adds:

- its name in the docstring and the ``__all__`` of ``qarp.toolkits``;
- tests in ``tests/test_toolkits/test_<name>/``;
- an example in ``examples/toolkits/<name>/``;
- ``docs/api/qarp.toolkits.<name>.rst``, and a page
  ``docs/source/toolkits/<name>.rst`` in a ``toctree`` on this one;
- its own lines in ``CODEOWNERS``.

An optional dependency is an extra in ``pyproject.toml``.  It also joins ``full`` and
``full-dev``: the notebook job installs the first and the test job the second.

``tests/conftest.py`` and ``tests/strategies.py`` do not import a toolkit at module
scope, which would load it in every test session.
