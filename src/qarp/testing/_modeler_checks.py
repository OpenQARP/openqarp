"""``check_resource_modeler``: the §19 modeler rules a §20 extension relies on."""

import dataclasses

import qarpx as qx

from ..resources import Provenance, ResourceModeler, ResourceVector, Stage, count_resources

_CLAUSE = (
    "a modeler fills only t_count_modeled and extras, tags provenance.modeler with "
    "its name, and nulls t_count_modeled on an opaque Custom (§19)"
)
_MODELED = {"t_count_modeled", "extras", "provenance"}


def _expect(ok: bool, check: str, detail: str) -> None:
    if not ok:
        raise AssertionError(
            f"check_resource_modeler [{check}] {detail}  (conventions §20: {_CLAUSE})"
        )


def _stream(opaque: bool) -> list:
    cmds = [
        qx.Command(qx.GateType.H, 0),
        qx.Command(qx.GateType.CX, 0, 1),
        qx.Command(qx.GateType.Rz, 1, 0.3),
        qx.Command(qx.GateType.T, 0),
    ]
    return cmds + [qx.Command(qx.GateType.Custom, 0)] if opaque else cmds


def check_resource_modeler(modeler: ResourceModeler) -> None:
    """Check a ``ResourceModeler`` against the §19 rules on two small streams.

    Raises:
        AssertionError: naming the failed check and the clause.
    """
    name = getattr(modeler, "name", None)
    _expect(isinstance(name, str) and bool(name), "name", f"name is {name!r}, not a non-empty str")
    for opaque in (False, True):
        cmds = _stream(opaque)
        vector = count_resources(cmds, provenance=Provenance(stage=Stage.OPTIMIZED))
        out = modeler.model(cmds, vector)
        _expect(isinstance(out, ResourceVector), "returns", f"model returned {type(out).__name__}")
        changed = [
            f.name
            for f in dataclasses.fields(ResourceVector)
            if f.name not in _MODELED and getattr(out, f.name) != getattr(vector, f.name)
        ]
        _expect(not changed, "counted fields", f"model rewrote {changed}")
        _expect(
            dataclasses.replace(out.provenance, modeler=None) == vector.provenance,
            "provenance",
            f"model changed provenance beyond its modeler tag: {out.provenance}",
        )
        _expect(
            out.provenance.modeler == name,
            "provenance",
            f"provenance.modeler is {out.provenance.modeler!r}, not {name!r}",
        )
        if opaque:
            _expect(
                out.t_count_modeled is None,
                "Custom opacity",
                f"t_count_modeled is {out.t_count_modeled} over a stream with a Custom",
            )
