# Copyright (c) 2026, BAAI. All rights reserved.
"""CPU tests for MUSA runtime patch installation against mock MT-TE modules."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from megatron.plugin.mthreads.extensions import transformer_engine as te_compat


@pytest.fixture
def fake_te(monkeypatch):
    root = ModuleType("transformer_engine")
    monkeypatch.setitem(sys.modules, root.__name__, root)
    for path in (
        "pytorch",
        "pytorch.attention",
        "pytorch.distributed",
        "pytorch.module",
        "pytorch.module.layernorm_linear",
        "pytorch.module.layernorm_mlp",
        "pytorch.module.linear",
    ):
        module = ModuleType(f"transformer_engine.{path}")
        parent, name = module.__name__.rsplit(".", 1)
        setattr(sys.modules[parent], name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return root.pytorch


@pytest.mark.parametrize("requires_monitor", [False, True])
def test_grouped_linear_monitor_only_for_affected_te(monkeypatch, fake_te, requires_monitor):
    def affected_forward():
        from musa_patch.mem_utils import MemMonitor

        return MemMonitor.max_token_num

    grouped = ModuleType("transformer_engine.pytorch.module.grouped_linear")
    grouped._GroupedLinear = Mock(forward=affected_forward if requires_monitor else lambda: None)
    monkeypatch.setitem(sys.modules, grouped.__name__, grouped)
    monkeypatch.setattr(te_compat.importlib.util, "find_spec", lambda name: None)
    for name in ("musa_patch", "musa_patch.mem_utils"):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    te_compat.apply_musa_te_grouped_linear_patch()
    assert ("musa_patch" in sys.modules) == requires_monitor
    if requires_monitor:
        assert affected_forward() == 0
        existing = sys.modules["musa_patch"]
        te_compat.apply_musa_te_grouped_linear_patch()
        assert sys.modules["musa_patch"] is existing
