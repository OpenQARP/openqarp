"""Conformance kit for extensions (conventions §20).  Public depth: flat.

``check_engine`` runs a third-party engine through the §20 engine contract
against analytic values and returns the checks it had nothing to try on
that engine.  ``check_resource_modeler`` checks the §19 modeler rules; an
engine with a modeler passes it ``engine.resource_modeler()`` separately.
Both raise ``AssertionError`` naming the failed check and the §20 clause it
enforces, so any test runner reports them, and both work under
``python -O``.  Submodules are private.
"""

from ._engine_checks import check_engine
from ._modeler_checks import check_resource_modeler

__all__ = ["check_engine", "check_resource_modeler"]
