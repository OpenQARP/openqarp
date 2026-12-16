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
        out[name] = _Module(name, package, ast.parse(path.read_text(encoding="utf-8")))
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


def _resolve(dotted: str, bindings: dict[str, str]) -> str | None:
    root, dot, rest = dotted.partition(".")
    return bindings[root] + dot + rest if root in bindings else None


def _bindings(module: _Module) -> dict[str, str]:
    """Local name -> dotted path, for every import in the module and every
    plain assignment of an imported name.  Scopes are not told apart."""
    out: dict[str, str] = {}
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                out[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                path = f"{_from_base(node, module.anchor)}.{alias.name}"
                out[alias.asname or alias.name] = path
    for node in ast.walk(module.tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        dotted = _dotted(node.value)
        resolved = _resolve(dotted, out) if dotted else None
        if resolved is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            out.update({target.id: resolved for target in targets if isinstance(target, ast.Name)})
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
    """The layer imports nothing and holds packages only."""
    modules = _modules(root)
    imported = {
        (_LAYER, base if name is None else f"{base}.{name}")
        for base, name in _imports(modules[_LAYER])
    }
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


def _lazy_names(module: _Module) -> set[str]:
    """Keys of the mapping passed to ``qarp._lazy.lazy_exports``."""
    called = {
        alias.asname or alias.name
        for node in ast.walk(module.tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "lazy_exports"
    }
    names: set[str] = set()
    for node in ast.walk(module.tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) in called):
            continue
        mapping = node.args[1] if len(node.args) == 2 else None
        if not isinstance(mapping, ast.Dict):
            raise ValueError(f"{module.name}: lazy_exports mapping is not a literal dict")
        for key in mapping.keys:
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                raise ValueError(f"{module.name}: lazy_exports key is not a literal name")
            names.add(key.value)
    return names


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
    return names | _lazy_names(module) if read else None


def _assigned_names(target: ast.expr) -> set[str]:
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for element in target.elts for name in _assigned_names(element)}
    return {target.id} if isinstance(target, ast.Name) else set()


def _defined_names(module: _Module) -> set[str]:
    """Public names a module defines at top level; what it imports is left out."""
    names: set[str] = set()
    for node in module.tree.body:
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
            target = _resolve(dotted, bindings) if dotted else None
            if target is not None and in_core(target) and not _is_public_path(modules, target):
                yield target
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            target = _string_target(node.value, module.anchor)
            if target is not None and in_core(target) and _has_private_part(target):
                yield target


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
    return out


def _base_target(base: ast.expr, module: _Module, modules: dict[str, _Module]) -> str | None:
    """Dotted path a class base refers to, followed through the toolkit's own
    re-imports; ``None`` for a base that is not an imported name."""
    dotted = _dotted(base.value if isinstance(base, ast.Subscript) else base)
    target = _resolve(dotted, _bindings(module)) if dotted else None
    seen: set[str] = set()
    # A name assigned from its own attribute grows the path on every pass.
    while target and _within(target, _LAYER) and target not in seen and len(seen) <= len(modules):
        seen.add(target)
        owner, rest = target, ""
        while owner not in modules or not rest:
            owner, _, name = owner.rpartition(".")
            rest = f"{name}.{rest}" if rest else name
        target = _resolve(rest, _bindings(modules[owner])) or target
    return target


def toolkit_classes_with_a_core_base(root: Path) -> Violations:
    modules = _modules(root)
    out = set()
    for module, _ in _toolkit_modules(modules):
        for node in ast.walk(module.tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for base in node.bases:
                target = _base_target(base, module, modules)
                if target is None or _within(target, _LAYER) or _within(target, "qarp.errors"):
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
