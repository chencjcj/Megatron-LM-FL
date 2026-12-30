# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA distributed plugin regression tests."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.tensor_parallel import mappings as core_mappings
from megatron.plugin import decorators
from megatron.plugin.mthreads.distributed import collectives
from megatron.plugin.mthreads.tensor_parallel import mappings as musa_mappings
from megatron.plugin.platform import get_platform
from tests.unit_tests import test_mthreads_runtime as te_fixtures
from tests.unit_tests.mthreads_helpers import _FakeMusaTensor

fake_te = te_fixtures.fake_te

_MUSA_LAZY_OVERRIDES = {
    "parallel_state.initialize_model_parallel": (
        "megatron.plugin.mthreads.distributed.collectives.initialize_model_parallel"
    ),
    "mappings._reduce_scatter_along_first_dim": (
        "megatron.plugin.mthreads.tensor_parallel.mappings._reduce_scatter_along_first_dim"
    ),
}


@pytest.mark.parametrize("method_key,impl_path", _MUSA_LAZY_OVERRIDES.items())
def test_musa_lazy_override_registration(method_key, impl_path):
    assert decorators._lazy_registry[method_key]["musa"] == impl_path


@pytest.fixture
def isolated_override_registry(monkeypatch):
    """Keep per-process vendor dispatch caches unchanged after each probe."""
    monkeypatch.setattr(decorators, "_plugin_registry", {})
    monkeypatch.setattr(decorators, "_plugin_impl_cache", {})
    monkeypatch.setattr(decorators, "_original_impl_cache", set())
    monkeypatch.setattr(
        decorators,
        "_lazy_registry",
        {key: dict(vendors) for key, vendors in decorators._lazy_registry.items()},
    )


@pytest.mark.parametrize("case", ["no_split_sizes", "no_group", "single_rank", "cpu_device"])
def test_reduce_scatter_delegates_unmodified_paths(case):
    input_ = torch.randn(4, 2)
    if case != "cpu_device":
        input_ = _FakeMusaTensor(input_)
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    split_sizes = [2, 2]
    if case == "no_split_sizes":
        split_sizes = None
    elif case == "no_group":
        group = None
    elif case == "single_rank":
        group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    expected = object()
    with patch.object(
        core_mappings._reduce_scatter_along_first_dim, "__wrapped__", return_value=expected
    ) as original:
        result = musa_mappings._reduce_scatter_along_first_dim(input_, group, split_sizes)

    assert result is expected
    original.assert_called_once_with(input_, group, split_sizes, False)


@pytest.mark.parametrize("rank", [0, 1])
def test_reduce_scatter_pads_uneven_splits(monkeypatch, rank):
    split_sizes = [2, 1]
    hidden = 2
    input_data = torch.arange(6, dtype=torch.float32).view(3, hidden) + rank * 100
    group = SimpleNamespace(size=lambda: 2, rank=lambda: rank)
    fake = _FakeMusaTensor(input_data)

    def fake_reduce_scatter_tensor(output, padded, group=None):
        max_split = output.shape[0]
        output.data.copy_(padded.data[rank * max_split : (rank + 1) * max_split])

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", fake_reduce_scatter_tensor)

    result = musa_mappings._reduce_scatter_along_first_dim(fake, group, split_sizes)

    expected = input_data[:2] if rank == 0 else input_data[2:]
    torch.testing.assert_close(result.data, expected)


@pytest.mark.parametrize("enabled", [False, True])
def test_comm_warmup_after_init(monkeypatch, isolated_override_registry, enabled):
    from megatron.core import parallel_state
    from megatron.plugin.mthreads.distributed import collectives

    monkeypatch.setenv("MG_FL_PREFER", "musa")
    monkeypatch.setenv("MG_FL_MUSA_EAGER_COMM_INIT", str(int(enabled)))
    calls = []
    initialize = parallel_state.initialize_model_parallel
    monkeypatch.setattr(initialize, "__wrapped__", lambda **kw: calls.append(kw))
    monkeypatch.setattr(collectives, "_warm_groups", lambda: calls.append("warm"))
    initialize(tensor_model_parallel_size=2)
    assert calls == [{"tensor_model_parallel_size": 2}] + (["warm"] if enabled else [])
    assert parallel_state.initialize_model_parallel is initialize


@pytest.mark.parametrize("device", ["cuda", "musa", "npu", "cpu"])
def test_hybrid_optimizer_uses_platform_device_type(monkeypatch, device):
    from megatron.core.optimizer.cpu_offloading import hybrid_optimizer

    platform = SimpleNamespace(device_name=lambda: device)
    monkeypatch.setattr(hybrid_optimizer, "cur_platform", platform)
    host = torch.ones(1)
    params = [host]
    if device != "cpu":
        params.append(SimpleNamespace(device=SimpleNamespace(type=device), numel=lambda: 2))
    optimizer = SimpleNamespace(param_groups=[{"params": params}], param_update_in_fp32=False)
    cpu, gpu, *_ = hybrid_optimizer.HybridDeviceOptimizer._get_sub_optimizer_param_groups(
        optimizer, offload_fraction=0
    )
    assert cpu[0]["params"] == [host]
    assert [p for group in gpu for p in group["params"]] == params[1:]


@pytest.fixture
def device():
    platform = get_platform()
    if platform.platform_name() != "musa":
        pytest.skip("S5000 kernel checks require MUSA")
    from tests.unit_tests.test_utilities import Utils, get_current_device

    platform.set_device(Utils.rank % platform.device_count())
    return get_current_device()


@pytest.mark.parametrize("preallocate", [False, True])
def test_cpu_grad_buffer_reuse(device, monkeypatch, preallocate):
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    monkeypatch.setenv("MG_FL_MUSA_PREALLOC_CPU_GRADS", str(int(preallocate)))
    x = torch.nn.Parameter(torch.ones(8, device=device))
    optimizer = HybridDeviceOptimizer(
        [x],
        offload_fraction=1.0,
        cpu_optimizer_cls=torch.optim.SGD,
        gpu_optimizer_cls=torch.optim.SGD,
        overlap_cpu_optimizer_d2h_h2d=False,
        lr=0.25,
    )
    host = optimizer.gpu_params_map_cpu_copy[x]
    assert (host in optimizer.cpu_copy_map_grad) == preallocate
    for gradient, expected in ((1.0, 0.75), (None, 0.75), (2.0, 0.25)):
        x.grad = None if gradient is None else torch.full_like(x, gradient)
        optimizer.step()
        assert host.grad is (None if gradient is None else optimizer.cpu_copy_map_grad[host])
        torch.testing.assert_close(x.detach().cpu(), torch.full((8,), expected))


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
