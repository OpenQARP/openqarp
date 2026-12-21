"""Dependency and class rules of ``qarp.toolkits`` (conventions §15).

Every check is a pure function of a source root: it parses the modules below
``<root>/qarp`` and imports none of them, so an optional extra that is not
installed changes nothing.  Each check runs on the real tree and on a planted
tree whose violations are listed by hand, which is what shows it can fail
while the layer is empty.
"""

import ast
import functools
import importlib
import re
from importlib.util import resolve_name
from pathlib import Path
from typing import Iterator, NamedTuple

import pytest

import qarp

_SRC = Path(qarp.__file__).parents[1]
_LAYER = "qarp.toolkits"
# Deepest dotted path a class base is followed to, far above any real one.
_MAX_PATH_DEPTH = 32
# A whole string that is a dotted module path: absolute in qarp, or relative.
_MODULE_PATH = re.compile(r"qarpx?(\.\w+)*|\.+[A-Za-z_]\w*(\.\w+)*")


class _Module(NamedTuple):
    name: str
    anchor: str  # the package a relative import resolves against
    tree: ast.Module


@functools.cache
def _modules(root: Path) -> dict[str, _Module]:
    out = {}
    for path in sorted((root / "qarp").rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        package = ".".join(parts[:-1])
        name = package if parts[-1] == "__init__" else ".".join(parts)
        # A package sorts before the module of its name, and Python imports it.
        if name not in out:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            out[name] = _Module(name, package, tree)
    return out


def _within(target: str, package: str) -> bool:
    return target == package or target.startswith(package + ".")


def _toolkit_of(module: str) -> str | None:
    """``qarp.toolkits.<name>`` for a module of a toolkit, else ``None``."""
    if not module.startswith(_LAYER + "."):
        return None
    return ".".join(module.split(".")[:3])


def _core_modules(modules: dict[str, _Module]) -> list[_Module]:
    return [m for m in modules.values() if not _within(m.name, _LAYER)]


def _toolkit_modules(modules: dict[str, _Module]) -> list[tuple[_Module, str]]:
    pairs = ((m, _toolkit_of(m.name)) for m in modules.values())
    return [(m, toolkit) for m, toolkit in pairs if toolkit is not None]


def _from_base(node: ast.ImportFrom, anchor: str) -> str:
    return resolve_name("." * node.level + (node.module or ""), anchor)


def _imports(module: _Module) -> Iterator[tuple[str, str | None]]:
    """``(module path, imported name)`` of every import statement at any depth;
    the name is ``None`` for a plain ``import``."""
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield _from_base(node, module.anchor), alias.name


def _string_target(text: str, anchor: str) -> str | None:
    if not _MODULE_PATH.fullmatch(text):
        return None
    # `import_module(".toolkits.x", package=...)` names its own anchor, so a
    # relative path that starts at the layer counts from any module.
    if text.lstrip(".").split(".")[0] == "toolkits":
        return "qarp." + text.lstrip(".")
    try:
        return resolve_name(text, anchor)
    except ImportError:  # more leading dots than parents: not a module path
        return None


def _references(module: _Module) -> Iterator[str]:
    """Every dotted path the module names: import statements, strings that are
    a module path, and reads of an attribute ``toolkits``."""
    for base, name in _imports(module):
        yield base if name is None else f"{base}.{name}"
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            target = _string_target(node.value, module.anchor)
            if target is not None:
                yield target
        elif isinstance(node, ast.Attribute) and node.attr == "toolkits":
            if isinstance(node.ctx, ast.Load):
                yield _LAYER


def _dotted(node: ast.AST) -> str | None:
    """``"a.b.c"`` for a chain of attributes on a name, else ``None``."""
    tail: list[str] = []
    while isinstance(node, ast.Attribute):
        tail.insert(0, node.attr)
        node = node.value
    return ".".join([node.id, *tail]) if isinstance(node, ast.Name) else None


def _resolve(dotted: str, bindings: dict[str, set[str]]) -> set[str]:
    root, dot, rest = dotted.partition(".")
    return {path + dot + rest for path in bindings.get(root, ())}


@functools.cache
def _bindings(module: _Module) -> dict[str, set[str]]:
    """Local name -> every dotted path it is bound to anywhere in the module,
    by an import or by a plain assignment of an imported name.  Scopes and
    order are not told apart, so a later binding hides none before it."""
    out: dict[str, set[str]] = {}
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                out.setdefault(alias.asname or top, set()).add(alias.name if alias.asname else top)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                path = f"{_from_base(node, module.anchor)}.{alias.name}"
                out.setdefault(alias.asname or alias.name, set()).add(path)
    for node in ast.walk(module.tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        dotted = _dotted(node.value)
        resolved = _resolve(dotted, out) if dotted else set()
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if resolved and isinstance(target, ast.Name):
                out.setdefault(target.id, set()).update(resolved)
    return out


Violations = set[tuple[str, str]]


def core_references_to_toolkits(root: Path) -> Violations:
    """``from qarp import *`` counts: it imports every namespace."""
    return {
        (module.name, target)
        for module in _core_modules(_modules(root))
        for target in _references(module)
        if _within(target, _LAYER) or target == "qarp.*"
    }


def toolkit_references_to_other_toolkits(root: Path) -> Violations:
    return {
        (module.name, target)
        for module, toolkit in _toolkit_modules(_modules(root))
        for target in _references(module)
        if (_within(target, _LAYER) and not _within(target, toolkit)) or target == "qarp.*"
    }


def toolkit_references_to_qarpx(root: Path) -> Violations:
    return {
        (module.name, target)
        for module, _ in _toolkit_modules(_modules(root))
        for target in _references(module)
        if _within(target, "qarpx")
    }


def layer_contents_other_than_toolkits(root: Path) -> Violations:
    """The layer imports nothing, by statement or by a string that names a
    module, and holds packages only."""
    modules = _modules(root)
    imported = {(_LAYER, target) for target in _references(modules[_LAYER])}
    toolkits = {toolkit for _, toolkit in _toolkit_modules(modules)}
    loose = {
        (toolkit, "not a package")
        for toolkit in toolkits
        if toolkit not in modules or modules[toolkit].anchor == _LAYER
    }
    return imported | loose


def _literal_names(node: ast.expr | None, where: str) -> set[str]:
    try:
        value = ast.literal_eval(node) if node is not None else None
    except ValueError:
        value = None
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError(f"{where}: __all__ is not a literal list of names")
    return set(value)


def _lazy_exports(module: _Module) -> dict[str, tuple[str | None, str | None]]:
    """``{name: (package, submodule)}`` of the mapping passed to
    ``qarp._lazy.lazy_exports``, called under its own name, an alias or as an
    attribute of ``qarp._lazy``.  ``package`` is the first argument, the
    module's own name for ``__name__``; either is ``None`` where it is not a
    literal."""
    bindings = _bindings(module)
    out: dict[str, tuple[str | None, str | None]] = {}
    for node in ast.walk(module.tree):
        dotted = _dotted(node.func) if isinstance(node, ast.Call) else None
        if dotted is None or "qarp._lazy.lazy_exports" not in _resolve(dotted, bindings):
            continue
        assert isinstance(node, ast.Call)
        mapping = node.args[1] if len(node.args) == 2 else None
        if not isinstance(mapping, ast.Dict):
            raise ValueError(f"{module.name}: lazy_exports mapping is not a literal dict")
        anchor = node.args[0]
        package: str | None = None
        if isinstance(anchor, ast.Name) and anchor.id == "__name__":
            package = module.name
        elif isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
            package = anchor.value
        for key, value in zip(mapping.keys, mapping.values, strict=True):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                raise ValueError(f"{module.name}: lazy_exports key is not a literal name")
            first = value.elts[0] if isinstance(value, ast.Tuple) and value.elts else None
            literal = isinstance(first, ast.Constant) and isinstance(first.value, str)
            out[key.value] = (package, first.value if literal else None)  # type: ignore[union-attr]
    return out


@functools.cache
def _declared_all(module: _Module) -> set[str] | None:
    """``__all__`` with the names its ``find_spec`` guards append, whether or
    not the extra is installed; ``None`` without an ``__all__``.  A form the
    parser cannot read raises, so no name is dropped silently."""
    names: set[str] = set()
    read = 0
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            names |= _literal_names(node.value, module.name)
            read += 1
    uses = sum(isinstance(n, ast.Name) and n.id == "__all__" for n in ast.walk(module.tree))
    if uses != read:
        raise ValueError(f"{module.name}: __all__ is used in a form this parser cannot read")
    return names | set(_lazy_exports(module)) if read else None


def _assigned_names(target: ast.expr) -> set[str]:
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for element in target.elts for name in _assigned_names(element)}
    return {target.id} if isinstance(target, ast.Name) else set()


def _module_level(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements that run at import: the body, and what ``if``, ``try`` and
    ``with`` hold, not the inside of a function or a class."""
    for node in statements:
        yield node
        for field in ("body", "orelse", "finalbody"):
            if isinstance(node, (ast.If, ast.Try, ast.With)):
                yield from _module_level(getattr(node, field, []))
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                yield from _module_level(handler.body)


def _defined_names(module: _Module) -> set[str]:
    """Public names a module defines at module level; what it imports is left out."""
    names: set[str] = set()
    for node in _module_level(module.tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {name for target in targets for name in _assigned_names(target)}
    return {name for name in names if not name.startswith("_")}


def _is_public_import(modules: dict[str, _Module], base: str, name: str | None) -> bool:
    if base not in modules or any(part.startswith("_") for part in base.split(".")):
        return False
    if name is None:
        return True
    declared = _declared_all(modules[base])
    return name in (_defined_names(modules[base]) if declared is None else declared)


def _has_private_part(target: str) -> bool:
    return any(part.startswith("_") and not part.endswith("__") for part in target.split("."))


def _is_public_path(modules: dict[str, _Module], target: str) -> bool:
    """Whether an attribute chain such as ``qarp.blocks.SimpleBlock.name`` goes
    through a public name of the innermost module it starts with."""
    owner, name = target, ""
    while owner not in modules:
        owner, _, name = owner.rpartition(".")
    if _has_private_part(target):
        return False
    return not name or name.startswith("__") or _is_public_import(modules, owner, name)


def _core_paths_off_the_surface(module: _Module, modules: dict[str, _Module]) -> Iterator[str]:
    """Core names used by attribute that are not public, and strings that name
    a private module of core."""

    def in_core(target: str | None) -> bool:
        exempt = (_LAYER, "qarp._lazy")
        return (
            target is not None
            and _within(target, "qarp")
            and not any(_within(target, package) for package in exempt)
        )

    bindings = _bindings(module)
    nodes = list(ast.walk(module.tree))
    inner = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
    for node in nodes:
        if isinstance(node, ast.Attribute) and id(node) not in inner:
            dotted = _dotted(node)
            for target in _resolve(dotted, bindings) if dotted else ():
                if in_core(target) and not _is_public_path(modules, target):
                    yield target
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            named = _string_target(node.value, module.anchor)
            if named is not None and in_core(named) and _has_private_part(named):
                yield named


def toolkit_uses_off_the_public_surface(root: Path) -> Violations:
    modules = _modules(root)
    out = set()
    for module, _ in _toolkit_modules(modules):
        out |= {(module.name, target) for target in _core_paths_off_the_surface(module, modules)}
        for base, name in _imports(module):
            target = base if name is None else f"{base}.{name}"
            if not _within(target, "qarp") or _within(target, _LAYER):
                continue
            if not _within(target, "qarp._lazy") and not _is_public_import(modules, base, name):
                out.add((module.name, target))
        # A lazy export is `from <submodule> import <name>`, run on first use
        # and resolved against the package the call names.
        for lazy_name, (package, submodule) in _lazy_exports(module).items():
            if package is None or submodule is None:
                raise ValueError(f"{module.name}: lazy export {lazy_name!r} is not literal")
            source = _string_target(submodule, package)
            if source is None or not _within(source, "qarp") or _within(source, _LAYER):
                continue
            if not _is_public_import(modules, source, lazy_name):
                out.add((module.name, f"{source}.{lazy_name}"))
    return out


def _base_targets(base: ast.expr, module: _Module, modules: dict[str, _Module]) -> set[str]:
    """Every dotted path a class base can refer to, each followed through the
    toolkit's own re-imports; empty for a base that is not an imported name."""
    dotted = _dotted(base.value if isinstance(base, ast.Subscript) else base)
    pending = _resolve(dotted, _bindings(module)) if dotted else set()
    seen: set[str] = set()
    ends: set[str] = set()
    while pending:
        target = min(pending)
        pending.discard(target)
        # A name assigned from its own attribute grows the path on every pass:
        # the depth is what bounds the walk, not the number of paths.
        if target in seen or target.count(".") > _MAX_PATH_DEPTH:
            continue
        seen.add(target)
        if not _within(target, _LAYER):
            ends.add(target)
            continue
        owner, rest = target, ""
        while owner not in modules or not rest:
            owner, _, name = owner.rpartition(".")
            rest = f"{name}.{rest}" if rest else name
        pending |= _resolve(rest, _bindings(modules[owner]))
    return ends


def toolkit_classes_with_a_core_base(root: Path) -> Violations:
    modules = _modules(root)
    out = set()
    for module, _ in _toolkit_modules(modules):
        for node in ast.walk(module.tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for base in node.bases:
                for target in _base_targets(base, module, modules):
                    if _within(target, "qarp.errors"):
                        continue
                    if _within(target, "qarp") or _within(target, "qarpx"):
                        out.add((f"{module.name}:{node.name}", target))
    return out


CHECKS = [
    core_references_to_toolkits,
    layer_contents_other_than_toolkits,
    toolkit_references_to_other_toolkits,
    toolkit_references_to_qarpx,
    toolkit_uses_off_the_public_surface,
    toolkit_classes_with_a_core_base,
]


# ── The real tree ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("check", CHECKS)
def test_qarp_follows_the_toolkit_rules(check):
    assert (_SRC / "qarp" / "toolkits" / "__init__.py").exists()
    assert check(_SRC) == set()


def _public_core_modules() -> list[str]:
    return [
        module.name
        for module in _core_modules(_modules(_SRC))
        if not any(part.startswith("_") for part in module.name.split("."))
    ]


@pytest.mark.parametrize("name", _public_core_modules())
def test_parsed_exports_match_the_imported_module(name):
    """The public-path check trusts the parser; the oracle is the runtime
    ``__all__``.  A name the parser adds must be one whose extra is missing."""
    from qarp._lazy import MissingExtraError

    module = importlib.import_module(name)
    declared = _declared_all(_modules(_SRC)[name])
    if declared is None:
        assert not hasattr(module, "__all__")
        return
    assert set(module.__all__) <= declared
    for gated in declared - set(module.__all__):
        with pytest.raises(MissingExtraError):
            getattr(module, gated)


# ── Planted trees ──────────────────────────────────────────────────────────


def _plant(root: Path, files: dict[str, str]) -> Path:
    """Write ``files`` and an empty ``__init__.py`` in every package they need."""
    for name, source in files.items():
        path = root / "qarp" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    for directory in [root / "qarp", *(p for p in (root / "qarp").rglob("*") if p.is_dir())]:
        (directory / "__init__.py").touch()
    return root


CORE = {
    "__init__.py": '__all__ = ["blocks", "errors", "graphs", "operators", "toolkits"]\n',
    "errors.py": "class CapabilityError(Exception): ...\n",
    "_lazy.py": "def lazy_exports(package, exports): ...\n",
    "blocks/__init__.py": (
        "import importlib.util\n"
        "from .._lazy import lazy_exports as _lazy_exports\n"
        "from ._block import SimpleBlock\n"
        '__all__ = ["SimpleBlock"]\n'
        'if importlib.util.find_spec("quimb") is not None:\n'
        '    __all__ += ["GuardedBlock"]\n'
        '__getattr__, __dir__ = _lazy_exports(__name__, {"LazyBlock": ("._lazy_block", "q", "e")})\n'
    ),
    "blocks/_block.py": "class SimpleBlock: ...\n",
    "graphs/__init__.py": (
        "from qarp._lazy import lazy_exports\n"
        '__all__: list[str] = ["Graph"]\n'
        "class Graph: ...\n"
        "class Unlisted: ...\n"
        '__getattr__, __dir__ = lazy_exports(__name__, {"Hypergraph": ("._h", "h", "e")})\n'
    ),
    "_notes.py": 'NOTE = "qarp.toolkits.x is not used"\nREST = "....more"\n',
    "operators/__init__.py": '__all__ = ["models"]\n',
    "operators/models.py": (
        "from ._fermion import FermionOperator\n"
        "FermionOperator.__doc__ = 'an attribute target defines no name'\n"
        "Lattice = dict\n"
        "Pair, (Triple, _) = dict, (dict, 0)\n"
        "SIZE: int = 4\n"
        "async def stream(): ...\n"
        "def fermi_hubbard(): ...\n"
        "def _private(): ...\n"
    ),
    "operators/_fermion.py": "class FermionOperator: ...\n",
}
CLEAN_TOOLKIT = {
    "toolkits/clean/__init__.py": (
        '"""Nothing in ``qarp.toolkits.other`` is used here."""\n'
        "from qarp._lazy import lazy_exports\n"
        "from ._a import Model\n"
        '__all__ = ["Model"]\n'
        '__getattr__, __dir__ = lazy_exports(__name__, {"Reader": ("._b", "pandas", "clean")})\n'
    ),
    "toolkits/clean/_a.py": (
        "import typing\n"
        "import numpy as np\n"
        "import qarp.blocks\n"
        "from qarp import _lazy, blocks, errors\n"
        "from qarp.operators import models\n"
        "from qarp.blocks import GuardedBlock, LazyBlock, SimpleBlock\n"
        "from qarp.errors import CapabilityError\n"
        "from qarp.graphs import Graph, Hypergraph\n"
        "from qarp.operators.models import SIZE, Lattice, Pair, Triple, fermi_hubbard, stream\n"
        "from qarp.toolkits.clean._b import Base\n"
        "from . import _b\n"
        'SUFFIX = ".csv"\n'
        'PUBLIC = "qarp.blocks"\n'
        "class Model(Base): ...\n"
        "class Other(_b.Base): ...\n"
        "class Inner(_b.Outer.Inner): ...\n"
        "Alias = Base\n"
        "class ByAlias(Alias): ...\n"
        "class Failure(CapabilityError): ...\n"
        "class Failure2(errors.CapabilityError): ...\n"
        "class Shape(typing.Protocol): ...\n"
        "class Trainer:\n"
        "    def __init__(self): self.toolkits = []\n"
        "    def fit(self): return SimpleBlock(), SimpleBlock.__name__, blocks.__doc__\n"
        "USES = np._globals, _lazy.lazy_exports, models.Lattice, blocks.LazyBlock.name\n"
    ),
    "toolkits/clean/_b.py": "class Base: ...\nclass Outer:\n    class Inner: ...\n",
}


def test_a_clean_tree_has_no_violations(tmp_path):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT)
    assert {check.__name__: check(root) for check in CHECKS} == {
        check.__name__: set() for check in CHECKS
    }


_X = "qarp.toolkits.x"


@pytest.mark.parametrize(
    ("file", "source", "target"),
    [
        ("blocks/_m.py", "import qarp.toolkits.x", _X),
        ("blocks/_m.py", "import numpy, qarp.toolkits.x as y", _X),
        ("blocks/_m.py", "from qarp import errors, toolkits", _LAYER),
        ("blocks/_m.py", "from qarp import toolkits, errors", _LAYER),
        ("blocks/_m.py", "from qarp.toolkits import x", _X),
        ("blocks/_m.py", "from qarp.toolkits.x import f", f"{_X}.f"),
        ("blocks/_m.py", "from qarp import *", "qarp.*"),
        ("blocks/_m.py", "from ..toolkits import x", _X),
        ("blocks/_m.py", "from .. import toolkits", _LAYER),
        ("blocks/sub/__init__.py", "from ...toolkits import x", _X),
        ("_m.py", "from . import toolkits", _LAYER),
        ("__init__.py", "from . import toolkits", _LAYER),
        ("__init__.py", "from .toolkits import x", _X),
        ("blocks/_m.py", "def f():\n    import qarp.toolkits.x", _X),
        ("blocks/_m.py", "if TYPE_CHECKING:\n    from qarp.toolkits import x", _X),
        ("blocks/_m.py", "importlib.import_module('qarp.toolkits.x')", _X),
        ("blocks/_m.py", "__import__('qarp.toolkits.x')", _X),
        ("blocks/_m.py", "from importlib import import_module as im\nim('qarp.toolkits.x')", _X),
        ("blocks/_m.py", "import_module(name='qarp.toolkits.x')", _X),
        ("blocks/_m.py", "import_module('.toolkits.x', package='qarp')", _X),
        ("blocks/_m.py", "import_module('..toolkits.x', __package__)", _X),
        ("blocks/_m.py", "NAME = 'qarp.toolkits.x'\nimport_module(NAME)", _X),
        ("graphs/__init__.py", "_lazy_exports(__name__, {'G': ('..toolkits.x', 'd', 'e')})", _X),
        ("blocks/_m.py", "import qarp as q\nq.toolkits.x.f()", _LAYER),
    ],
)
def test_a_core_reference_to_a_toolkit_is_reported(tmp_path, file, source, target):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {file: source})
    package = ["qarp", *file.removesuffix(".py").split("/")]
    module = ".".join(package).removesuffix(".__init__")
    assert core_references_to_toolkits(root) == {(module, target)}


@pytest.mark.parametrize(
    ("source", "targets"),
    [
        ("import qarp.toolkits.clean", {"qarp.toolkits.clean"}),
        ("from qarp import toolkits\ntoolkits.clean", {_LAYER}),
        ("from qarp import *", {"qarp.*"}),
        ("from .. import clean", {"qarp.toolkits.clean"}),
        ("from ..clean import Model", {"qarp.toolkits.clean.Model"}),
        ("import_module('..clean', __package__)", {"qarp.toolkits.clean"}),
        ("import_module('.clean', package='qarp.toolkits')", {_LAYER}),
        ("import_module('.toolkits.clean', package='qarp')", {"qarp.toolkits.clean"}),
        ("import qarp\nqarp.toolkits.clean", {_LAYER}),
    ],
)
def test_a_reference_to_another_toolkit_is_reported(tmp_path, source, targets):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bad/_m.py": source})
    expected = {("qarp.toolkits.bad._m", target) for target in targets}
    assert toolkit_references_to_other_toolkits(root) == expected


def test_a_toolkit_whose_name_starts_like_another_is_another(tmp_path):
    files = {"toolkits/cle/_m.py": "import qarp.toolkits.clean"}
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | files)
    expected = {("qarp.toolkits.cle._m", "qarp.toolkits.clean")}
    assert toolkit_references_to_other_toolkits(root) == expected


@pytest.mark.parametrize(
    ("file", "source", "expected"),
    [
        ("__init__.py", "from . import clean", (_LAYER, "qarp.toolkits.clean")),
        ("__init__.py", "import qarpx", (_LAYER, "qarpx")),
        ("__init__.py", "from qarp.blocks import SimpleBlock", (_LAYER, "qarp.blocks.SimpleBlock")),
        ("single.py", "", ("qarp.toolkits.single", "not a package")),
        ("_shared.py", "", ("qarp.toolkits._shared", "not a package")),
        ("__init__.py", "from qarp import errors", (_LAYER, "qarp.errors")),
        ("__init__.py", "__import__('qarpx')", (_LAYER, "qarpx")),
        ("__init__.py", "import_module('qarp.toolkits.clean')", (_LAYER, "qarp.toolkits.clean")),
        (
            "__init__.py",
            "__getattr__, __dir__ = lazy(__name__, {'Model': ('.clean', 'd', 'e')})",
            (_LAYER, "qarp.toolkits.clean"),
        ),
    ],
)
def test_the_layer_holds_packages_and_imports_nothing(tmp_path, file, source, expected):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {f"toolkits/{file}": source})
    assert layer_contents_other_than_toolkits(root) == {expected}


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("import qarpx as qx", "qarpx"),
        ("from qarpx import Param", "qarpx.Param"),
        ("def f():\n    import qarpx", "qarpx"),
        ("import_module('qarpx')", "qarpx"),
    ],
)
def test_a_toolkit_import_of_qarpx_is_reported(tmp_path, source, target):
    root = _plant(tmp_path, CORE | {"blocks/_q.py": source, "toolkits/bad/_m.py": source})
    assert toolkit_references_to_qarpx(root) == {("qarp.toolkits.bad._m", target)}


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("import qarp.blocks._block", "qarp.blocks._block"),
        ("from qarp.blocks import _block", "qarp.blocks._block"),
        ("from qarp.blocks._block import SimpleBlock", "qarp.blocks._block.SimpleBlock"),
        ("from ...blocks._block import SimpleBlock", "qarp.blocks._block.SimpleBlock"),
        ("from qarp.blocks import Undeclared", "qarp.blocks.Undeclared"),
        ("from qarp.blocks import *", "qarp.blocks.*"),
        (
            "from qarp.operators.models import FermionOperator",
            "qarp.operators.models.FermionOperator",
        ),
        ("from qarp.operators.models import _private", "qarp.operators.models._private"),
        ("import qarp.nowhere", "qarp.nowhere"),
        ("from qarp import blocks\nblocks._block.SimpleBlock()", "qarp.blocks._block.SimpleBlock"),
        ("import qarp.blocks\nqarp.blocks._block", "qarp.blocks._block"),
        ("import qarp.blocks as b\nc = b\nc._qx.Param", "qarp.blocks._qx.Param"),
        ("import_module('qarp.blocks._block')", "qarp.blocks._block"),
        (
            "from qarp.operators import models\nmodels.FermionOperator()",
            "qarp.operators.models.FermionOperator",
        ),
        ("from qarp import blocks\nblocks.Undeclared.x", "qarp.blocks.Undeclared.x"),
        ("from qarp.graphs import Unlisted", "qarp.graphs.Unlisted"),
        (
            "from qarp._lazy import lazy_exports\n"
            "lazy_exports(__name__, {'FermionOperator': ('qarp.operators.models', 'd', 'e')})",
            "qarp.operators.models.FermionOperator",
        ),
        (
            "from qarp import _lazy\n"
            "_lazy.lazy_exports(__name__, {'Undeclared': ('....blocks', 'd', 'e')})",
            "qarp.blocks.Undeclared",
        ),
    ],
)
def test_a_toolkit_use_off_the_public_surface_is_reported(tmp_path, source, target):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bad/_m.py": source})
    assert toolkit_uses_off_the_public_surface(root) == {("qarp.toolkits.bad._m", target)}


@pytest.mark.parametrize(
    "source",
    [
        "__all__ = [*names, 'a']",
        "__all__ = names + ['a']",
        "__all__ = ['a']\n__all__.append('b')",
        "__all__ = ['a']\n__all__ += names",
        "__all__ = ('a',)",
        "__all__ = ['a', 1]",
        "__all__: list[str]",
        "__all__ = ['a']\n__all__ *= 2",
        "from .._lazy import lazy_exports\n__all__ = []\nlazy_exports(__name__, {**D})",
        "from .._lazy import lazy_exports\n__all__ = []\nlazy_exports(package=__name__, exports={})",
        "from .._lazy import lazy_exports as le\n__all__ = []\nle(__name__, MAPPING)",
    ],
)
def test_an_unreadable_export_list_is_an_error(tmp_path, source):
    files = {"graphs/__init__.py": source, "toolkits/t/_m.py": "from qarp.graphs import a"}
    with pytest.raises(ValueError, match="qarp.graphs"):
        toolkit_uses_off_the_public_surface(_plant(tmp_path, files))


def test_classes_with_a_core_base_are_reported(tmp_path):
    source = (
        "import qarp.blocks\n"
        "import qarpx as qx\n"
        "from qarp import blocks, optimizers as opt\n"
        "from qarp.blocks import SimpleBlock, SimpleBlock as Renamed\n"
        "from . import Twice, _reimport, same\n"
        "from ._reimport import Hidden\n"
        "Assigned = blocks.SimpleBlock\n"
        "Again = Assigned\n"
        "First = Second = SimpleBlock\n"
        "Annotated: type = SimpleBlock\n"
        "class ByName(SimpleBlock): ...\n"
        "class ByAlias(Renamed): ...\n"
        "class ByModule(blocks.SimpleBlock): ...\n"
        "class ByFullPath(qarp.blocks.SimpleBlock): ...\n"
        "class ByExtensionPoint(opt.Optimizer): ...\n"
        "class ByBackend(qx.Block): ...\n"
        "class ByReimport(Hidden): ...\n"
        "class ByTwoReimports(Twice): ...\n"
        "class BySiblingModule(_reimport.blocks.SimpleBlock): ...\n"
        "class ByAssignment(Again): ...\n"
        "class ByChain(Second): ...\n"
        "class ByAnnotated(Annotated): ...\n"
        "class BySameName(same): ...\n"
        "class ByGeneric(SimpleBlock[int]): ...\n"
        "class SecondBase(dict, SimpleBlock): ...\n"
        "class Holder:\n"
        "    class Nested(SimpleBlock): ...\n"
        "def make():\n"
        "    from qarp.blocks import SimpleBlock as Inside\n"
        "    Local = Inside\n"
        "    class Local2(Local): ...\n"
        "    class Local3(Inside): ...\n"
    )
    files = {
        "toolkits/bad/_m.py": source,
        "toolkits/bad/__init__.py": (
            "from ._reimport import Hidden as Twice\nfrom .same import same\n"
        ),
        "toolkits/bad/same.py": "from qarp.blocks import SimpleBlock as same\n",
        "toolkits/bad/_reimport.py": (
            "from qarp import blocks\nfrom qarp.blocks import SimpleBlock as Hidden\n"
        ),
    }
    expected = {
        "ByName": "qarp.blocks.SimpleBlock",
        "ByAlias": "qarp.blocks.SimpleBlock",
        "ByModule": "qarp.blocks.SimpleBlock",
        "ByFullPath": "qarp.blocks.SimpleBlock",
        "ByExtensionPoint": "qarp.optimizers.Optimizer",
        "ByBackend": "qarpx.Block",
        "ByReimport": "qarp.blocks.SimpleBlock",
        "ByTwoReimports": "qarp.blocks.SimpleBlock",
        "BySiblingModule": "qarp.blocks.SimpleBlock",
        "ByAssignment": "qarp.blocks.SimpleBlock",
        "ByChain": "qarp.blocks.SimpleBlock",
        "ByAnnotated": "qarp.blocks.SimpleBlock",
        "BySameName": "qarp.blocks.SimpleBlock",
        "ByGeneric": "qarp.blocks.SimpleBlock",
        "SecondBase": "qarp.blocks.SimpleBlock",
        "Nested": "qarp.blocks.SimpleBlock",
        "Local2": "qarp.blocks.SimpleBlock",
        "Local3": "qarp.blocks.SimpleBlock",
    }
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | files)
    assert toolkit_classes_with_a_core_base(root) == {
        (f"qarp.toolkits.bad._m:{name}", target) for name, target in expected.items()
    }


def test_a_base_that_resolves_to_itself_ends(tmp_path):
    """Each pass would add another ``.y`` to the path."""
    source = "import qarp.toolkits.t._m as me\nX = me.X.y\nclass M(X): ...\n"
    root = _plant(tmp_path, CORE | {"toolkits/t/_m.py": source})
    assert toolkit_classes_with_a_core_base(root) == set()


def test_a_toolkit_directory_without_an_init_is_reported(tmp_path):
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bare/_m.py": ""})
    (root / "qarp" / "toolkits" / "bare" / "__init__.py").unlink()
    assert layer_contents_other_than_toolkits(root) == {("qarp.toolkits.bare", "not a package")}


@pytest.mark.parametrize(
    "rebinding",
    [
        "def f():\n    from ._b import Base\n",
        "def f():\n    Base = _b.Base\n",
        "from ._b import Base\n",
    ],
)
def test_a_later_binding_does_not_hide_a_core_base(tmp_path, rebinding):
    """``Base`` names a core class where ``M`` is defined, whatever the name
    is bound to afterwards or in another scope."""
    source = f"from qarp.blocks import SimpleBlock as Base\nfrom . import _b\nclass M(Base): ...\n{rebinding}"
    files = {"toolkits/bad/_m.py": source, "toolkits/bad/_b.py": "class Base: ...\n"}
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | files)
    assert toolkit_classes_with_a_core_base(root) == {
        ("qarp.toolkits.bad._m:M", "qarp.blocks.SimpleBlock")
    }


def test_a_later_binding_does_not_hide_a_private_path(tmp_path):
    source = (
        "from qarp import blocks\n"
        "X = blocks._block.SimpleBlock\n"
        "def f():\n"
        "    from . import _b as blocks\n"
    )
    files = {"toolkits/bad/_m.py": source, "toolkits/bad/_b.py": ""}
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | files)
    assert toolkit_uses_off_the_public_surface(root) == {
        ("qarp.toolkits.bad._m", "qarp.blocks._block.SimpleBlock")
    }


def test_a_package_shadows_the_module_of_its_name(tmp_path):
    """Python imports ``m/__init__.py`` when ``m.py`` sits beside it."""
    files = {"toolkits/bad/m.py": "", "toolkits/bad/m/__init__.py": "import qarpx\n"}
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | files)
    assert toolkit_references_to_qarpx(root) == {("qarp.toolkits.bad.m", "qarpx")}


_LATE = "    def late(): ...\n"


@pytest.mark.parametrize(
    "models",
    [
        f"if sys.version_info >= (3, 12):\n{_LATE}",
        f"if sys.version_info >= (3, 12):\n    pass\nelse:\n{_LATE}",
        f"try:\n{_LATE}except ImportError:\n    pass\n",
        f"try:\n    import fast\nexcept ImportError:\n{_LATE}",
        f"try:\n    import fast\nexcept ImportError:\n    pass\nelse:\n{_LATE}",
        f"try:\n    import fast\nfinally:\n{_LATE}",
        f"with ctx():\n{_LATE}",
    ],
)
def test_a_name_defined_under_a_module_level_block_is_defined(tmp_path, models):
    files = {
        "operators/models.py": f"import sys\n{models}",
        "toolkits/t/_m.py": "from qarp.operators.models import late\n",
    }
    root = _plant(tmp_path, CORE | files)
    assert toolkit_uses_off_the_public_surface(root) == set()


@pytest.mark.parametrize("holder", ["def outer():\n", "class Outer:\n"])
def test_a_name_defined_inside_a_function_or_a_class_is_not_the_modules(tmp_path, holder):
    files = {
        "operators/models.py": f"{holder}{_LATE}",
        "toolkits/t/_m.py": "from qarp.operators.models import late\n",
    }
    root = _plant(tmp_path, CORE | files)
    assert toolkit_uses_off_the_public_surface(root) == {
        ("qarp.toolkits.t._m", "qarp.operators.models.late")
    }


def test_a_core_binding_is_kept_beside_one_that_sorts_before_it(tmp_path):
    """``b`` is ``qarp.blocks`` at module level and ``numpy`` in ``f``: the core
    path sorts last and counts all the same."""
    source = (
        "import qarp.blocks as b\n"
        "PRIVATE = b._block\n"
        "class M(b.SimpleBlock): ...\n"
        "def f():\n"
        "    import numpy as b\n"
    )
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bad/_m.py": source})
    assert toolkit_uses_off_the_public_surface(root) == {
        ("qarp.toolkits.bad._m", "qarp.blocks._block")
    }
    assert toolkit_classes_with_a_core_base(root) == {
        ("qarp.toolkits.bad._m:M", "qarp.blocks.SimpleBlock")
    }


def test_a_base_with_more_bindings_than_the_tree_has_modules_is_followed(tmp_path):
    """The backend path sorts after the forty of the toolkit's own, so it is
    the last one the walk reaches."""
    names = "".join(f"class A{i}: ...\n" for i in range(40))
    source = (
        "".join(f"from ._b import A{i} as Base\n" for i in range(40))
        + "from qarpx import Block as Base\nclass M(Base): ...\n"
    )
    files = {"toolkits/bad/_m.py": source, "toolkits/bad/_b.py": names}
    root = _plant(tmp_path, CORE | files)
    assert len(_modules(root)) < 40
    assert toolkit_classes_with_a_core_base(root) == {("qarp.toolkits.bad._m:M", "qarpx.Block")}


def test_a_lazy_export_resolves_against_the_package_it_names(tmp_path):
    source = (
        "from qarp._lazy import lazy_exports\n"
        "lazy_exports('qarp.operators', {'FermionOperator': ('.models', 'd', 'e')})\n"
    )
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bad/__init__.py": source})
    assert toolkit_uses_off_the_public_surface(root) == {
        ("qarp.toolkits.bad", "qarp.operators.models.FermionOperator")
    }


@pytest.mark.parametrize(
    "call",
    [
        "lazy_exports(__name__, {'F': (SUB, 'd', 'e')})",
        "lazy_exports(__name__, {'F': tuple(['.x', 'd', 'e'])})",
        "lazy_exports(PACKAGE, {'F': ('.x', 'd', 'e')})",
    ],
)
def test_a_toolkit_lazy_export_the_parser_cannot_read_is_an_error(tmp_path, call):
    source = f"from qarp._lazy import lazy_exports\n{call}\n"
    root = _plant(tmp_path, CORE | {"toolkits/bad/__init__.py": source})
    with pytest.raises(ValueError, match="qarp.toolkits.bad"):
        toolkit_uses_off_the_public_surface(root)


def test_a_method_named_lazy_exports_is_not_the_helper(tmp_path):
    source = (
        "class C:\n    def lazy_exports(self, *a): ...\n    def f(self): self.lazy_exports(1, 2)\n"
    )
    root = _plant(tmp_path, CORE | CLEAN_TOOLKIT | {"toolkits/bad/_m.py": source})
    assert toolkit_uses_off_the_public_surface(root) == set()


def test_a_file_that_does_not_parse_is_named(tmp_path):
    root = _plant(tmp_path, CORE | {"toolkits/bad/_m.py": "def broken(:\n"})
    with pytest.raises(SyntaxError) as info:
        toolkit_references_to_qarpx(root)
    assert str(info.value.filename).endswith("toolkits/bad/_m.py")
