# Copyright (c) 2026, BAAI. All rights reserved.
"""CPU tests for MUSA runtime patch installation against mock MT-TE modules."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from megatron.plugin.mthreads import runtime
from megatron.plugin.mthreads.distributed import collectives
from megatron.plugin.mthreads.extensions import attention
from megatron.plugin.mthreads.extensions import fla as gdn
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


@pytest.fixture
def mock_installers(monkeypatch):
    monkeypatch.setenv("MG_FL_MUSA_EAGER_COMM_INIT", "0")
    monkeypatch.setenv("MG_FL_MUSA_SERIAL_TP_COMM", "0")
    for module in (te_compat, gdn):
        for name in dir(module):
            if name.startswith("apply_"):
                monkeypatch.setattr(module, name, Mock())


def test_runtime_retry_and_idempotence(monkeypatch, fake_te, mock_installers):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "invalid")
    with pytest.raises(ValueError, match="MG_FL_MUSA_ATTN_BACKEND"):
        runtime.apply_musa_runtime_patches()

    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "sdpa")
    monkeypatch.setattr(attention, "is_rank_0", lambda: True)
    monkeypatch.setattr(attention, "logger", Mock())
    fake_te.attention.flash_attn_func = None
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_func is None
    attention.logger.info.assert_not_called()

    original = Mock()
    fake_te.attention.flash_attn_varlen_func = original
    runtime.apply_musa_runtime_patches()
    wrapped = fake_te.attention.flash_attn_varlen_func
    assert wrapped is not original
    attention.logger.info.assert_called_once()
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_varlen_func is wrapped
    attention.logger.info.assert_called_once()

    fake_te.attention.flash_attn_func = original
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_func is not original
    assert fake_te.attention.flash_attn_varlen_func is wrapped


def test_retry_after_partial_installation(monkeypatch, fake_te, mock_installers):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "sdpa")
    monkeypatch.setenv("MG_FL_MUSA_SERIAL_TP_COMM", "1")
    fake_te.attention.flash_attn_func = Mock()
    fake_te.distributed.allreduce = Mock()
    gdn.apply_musa_gdn_patch.side_effect = [RuntimeError("not ready"), None, None]
    with pytest.raises(RuntimeError, match="not ready"):
        runtime.apply_musa_runtime_patches()
    wrapped = fake_te.attention.flash_attn_func
    runtime.apply_musa_runtime_patches()
    collective = fake_te.distributed.allreduce
    # Even with attention and serial TP installed, other installers may need a retry.
    te_compat.apply_musa_te_layernorm_patch.reset_mock()
    runtime.apply_musa_runtime_patches()
    te_compat.apply_musa_te_layernorm_patch.assert_called_once()
    assert fake_te.attention.flash_attn_func is wrapped
    assert fake_te.distributed.allreduce is collective


def test_packed_fla_without_flash_attention(monkeypatch, fake_te):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "fla_s5000")
    monkeypatch.setenv("MG_FL_MUSA_TEFL_PACKED_FLA", "1")
    assert attention.apply_musa_attention_patch()
    packed = fake_te.attention.s5000_packed_fla
    assert callable(packed)
    assert attention.apply_musa_attention_patch()
    assert fake_te.attention.s5000_packed_fla is packed


def test_serial_tp_collectives(fake_te):
    def gather(input_, process_group, async_op=False, quantizer=None):
        return input_, process_group, async_op, quantizer

    def allreduce(input_, tp_group=None, async_op=False):
        return input_, tp_group, async_op

    assert not collectives.apply_musa_serial_tp_comm_patch()
    dist = fake_te.distributed
    dist.gather_along_first_dim = fake_te.module.linear.gather_along_first_dim = gather
    dist.allreduce = dist.reduce_scatter_along_first_dim = allreduce
    assert collectives.apply_musa_serial_tp_comm_patch()
    wrapped = dist.gather_along_first_dim
    assert fake_te.module.linear.gather_along_first_dim is wrapped
    assert wrapped(1, 2, True, 3) == (1, 2, False, 3)
    assert wrapped(1, process_group=2, async_op=True, quantizer=3) == (1, 2, False, 3)
    assert dist.allreduce(1, async_op=True) == (1, None, False)
    assert dist.reduce_scatter_along_first_dim(1, 2, True) == (1, 2, False)
    assert collectives.apply_musa_serial_tp_comm_patch()
    assert dist.gather_along_first_dim is wrapped


def test_serial_tp_late_collective_and_alias(monkeypatch, fake_te):
    dist = fake_te.distributed
    linear = fake_te.module.linear
    monkeypatch.delitem(sys.modules, linear.__name__)
    original = dist.allreduce = Mock()
    assert collectives.apply_musa_serial_tp_comm_patch()
    wrapped = dist.allreduce
    assert wrapped is not original

    monkeypatch.setitem(sys.modules, linear.__name__, linear)
    linear.allreduce = original
    unrelated = fake_te.module.layernorm_mlp.allreduce = Mock()
    gather = dist.gather_along_first_dim = Mock()
    assert collectives.apply_musa_serial_tp_comm_patch()
    assert linear.allreduce is dist.allreduce is wrapped
    assert fake_te.module.layernorm_mlp.allreduce is unrelated
    assert dist.gather_along_first_dim is not gather
    linear.allreduce(1, async_op=True)
    original.assert_called_once_with(1, async_op=False)


def test_late_attention_shares_recompute_cache(monkeypatch, fake_te):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "fla")
    monkeypatch.setenv("MG_FL_MUSA_ATTN_RECOMPUTE_CACHE", "1")
    monkeypatch.setattr(attention, "_FLA_CONFIGS_PATCHED", False)
    monkeypatch.setattr(attention, "_CACHED_ATTN_FN", None)
    monkeypatch.setattr(attention, "_install_checkpoint_cache_hooks", Mock())
    cached = Mock(side_effect=lambda q, *args, **kwargs: q)
    monkeypatch.setattr(attention, "_make_cached_attn", Mock(return_value=cached))
    for path in ("fla", "fla.ops", "fla.ops.attn", "fla.ops.attn.parallel"):
        module = ModuleType(path)
        monkeypatch.setitem(sys.modules, path, module)
        if "." in path:
            parent, name = path.rsplit(".", 1)
            setattr(sys.modules[parent], name, module)
    module.parallel_attn = Mock()

    q = torch.zeros(1, 2, 1, 256)
    fake_te.attention.flash_attn_func = Mock()
    assert attention.apply_musa_attention_patch()
    fake_te.attention.flash_attn_func(q, q, q, causal=True)
    fake_te.attention.flash_attn_varlen_func = Mock()
    assert attention.apply_musa_attention_patch()
    q = q.squeeze(0)
    cu = torch.tensor([0, 2])
    fake_te.attention.flash_attn_varlen_func(q, q, q, cu, cu, 2, 2, causal=True)
    assert cached.call_count == 2
    attention._make_cached_attn.assert_called_once()
    module.parallel_attn.assert_not_called()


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
