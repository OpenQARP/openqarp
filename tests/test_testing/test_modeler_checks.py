"""``qarp.testing.check_resource_modeler`` against the §19 modeler rules."""

import dataclasses

import pytest

from qarp.testing import check_resource_modeler
from tests.conftest import CountRzModeler


class _RewritesCounts(CountRzModeler):
    def model(self, commands, vector):
        return dataclasses.replace(super().model(commands, vector), n_gates=vector.n_gates + 1)


class _IgnoresCustom(CountRzModeler):
    def model(self, commands, vector):
        return vector.with_model(modeler=self.name, t_count_modeled=1.0, extras={})


class _Unnamed(CountRzModeler):
    name = ""


def test_passes_on_count_rz_modeler():
    check_resource_modeler(CountRzModeler())


@pytest.mark.parametrize(
    "modeler_cls, check",
    [(_RewritesCounts, "counted fields"), (_IgnoresCustom, "Custom opacity"), (_Unnamed, "name")],
)
def test_fails_on_broken_modeler(modeler_cls, check):
    with pytest.raises(AssertionError, match=rf"\[{check}\].*conventions §20"):
        check_resource_modeler(modeler_cls())
