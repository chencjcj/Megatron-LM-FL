# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA override dispatch and collective compatibility regressions."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp import uneven_dtensor as core_dtensor
from megatron.core.tensor_parallel import mappings as core_mappings
from megatron.core.transformer import attention as core_attention
from megatron.core.transformer.moe import moe_utils as core_moe
from megatron.plugin import decorators
from megatron.plugin.mthreads import _env as musa_env
from megatron.plugin.mthreads.distributed.fsdp import uneven_dtensor as musa_dtensor
from megatron.plugin.mthreads.tensor_parallel import mappings as musa_mappings
from megatron.plugin.mthreads.transformer import attention as musa_attention
from megatron.plugin.mthreads.transformer.moe import moe_utils as musa_moe
from megatron.plugin.platform import get_platform, platform_manager
from tests.unit_tests.test_utilities import Utils, get_current_device


@pytest.mark.parametrize("backend", ["mccl", "gloo"])
@pytest.mark.parametrize("local_rank", [0, 1, 2])
@pytest.mark.parametrize("equal_numel", [False, True])
def test_uneven_gather_preserves_values_and_outputs(backend, local_rank, equal_numel):
    inputs = [
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]).t(),
        torch.empty(0, 2),
        torch.tensor([[5.0, 6.0, 7.0]]),
    ]
    if equal_numel:
        inputs = [
            inputs[0],
            torch.tensor([[5.0, 6.0, 7.0, 8.0]]),
            torch.tensor([[9.0], [10.0], [11.0], [12.0]]),
        ]
    outputs = [torch.full_like(value, -1) for value in inputs]
    original_outputs = list(outputs)
    group = object()

    def gather_padded(gathered, source, group=None):
        assert source.numel() == max(value.numel() for value in inputs)
        local_numel = inputs[local_rank].numel()
        torch.testing.assert_close(source.flatten()[:local_numel], inputs[local_rank].flatten())
        torch.testing.assert_close(
            source.flatten()[local_numel:], source.new_zeros(source.numel() - local_numel)
        )
        assert len(gathered) == len(inputs)
        for destination, value in zip(gathered, inputs):
            assert destination.shape == source.shape
            destination.fill_(-99)
            destination.flatten()[: value.numel()].copy_(value.flatten())

    with (
        patch("torch.distributed.get_backend", return_value=backend),
        patch("torch.distributed.all_gather", side_effect=gather_padded) as gather,
    ):
        result = musa_dtensor._all_gather_uneven(outputs, inputs[local_rank], group=group)

    assert result is None
    assert gather.call_count == 1
    assert gather.call_args.kwargs["group"] is group
    for actual, original, expected in zip(outputs, original_outputs, inputs):
        assert actual is original
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("backend", ["mccl", "gloo"])
def test_all_empty_gather_skips_collective(backend):
    outputs = [torch.empty(0, 2), torch.empty(3, 0)]
    original_outputs = list(outputs)
    with (
        patch("torch.distributed.get_backend", return_value=backend),
        patch("torch.distributed.all_gather") as gather,
    ):
        assert musa_dtensor._all_gather_uneven(outputs, torch.empty(0, 2)) is None

    gather.assert_not_called()
    assert all(actual is original for actual, original in zip(outputs, original_outputs))


@pytest.mark.parametrize(
    "backend,shapes",
    [
        ("nccl", [(2, 2), (1, 2)]),
        ("mccl", [(2, 2), (2, 2)]),
        ("gloo", [(2, 2), (2, 2)]),
        ("mccl", []),
    ],
)
def test_gather_passthrough(backend, shapes):
    outputs = [torch.empty(shape) for shape in shapes]
    source = torch.ones(2, 2)
    group = object()
    expected = object()
    with (
        patch("torch.distributed.get_backend", return_value=backend),
        patch("torch.distributed.all_gather", return_value=expected) as gather,
    ):
        assert musa_dtensor._all_gather_uneven(outputs, source, group=group) is expected

    assert gather.call_count == 1
    assert gather.call_args.args[0] is outputs
    assert gather.call_args.args[1] is source
    assert gather.call_args.kwargs["group"] is group


@pytest.mark.parametrize("shape_pattern", ["equal", "uneven", "empty"])
def test_gather_distributed(shape_pattern):
    if get_platform().platform_name() != "musa":
        pytest.skip("Exercises the collective compatibility implementation on MUSA.")
    Utils.initialize_distributed()
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    sizes = [2 if shape_pattern == "equal" else r for r in range(world_size)]
    if shape_pattern == "empty":
        sizes = [0] * world_size
    expected = [
        torch.arange(size * 2, dtype=torch.float32).reshape(size, 2) + r * 10
        for r, size in enumerate(sizes)
    ]
    source = expected[rank].to(get_current_device())
    outputs = [torch.empty_like(value, device=source.device) for value in expected]
    original_outputs = list(outputs)

    result = musa_dtensor._all_gather_uneven(outputs, source, group=torch.distributed.group.WORLD)

    assert result is None
    for actual, original, value in zip(outputs, original_outputs, expected):
        assert actual is original
        torch.testing.assert_close(actual.cpu(), value)


@pytest.mark.parametrize(
    "device_type,fused,drop_and_pad",
    [("musa", True, False), ("musa", False, True), ("musa", True, True), ("cpu", False, False)],
)
def test_permute_delegates_unmodified_paths(device_type, fused, drop_and_pad):
    tokens = SimpleNamespace(device=SimpleNamespace(type=device_type))
    arguments = {
        "tokens": tokens,
        "routing_map": object(),
        "probs": object(),
        "num_out_tokens": 7,
        "fused": fused,
        "drop_and_pad": drop_and_pad,
        "tokens_per_expert": object(),
        "align_size": 16,
    }
    signature = inspect.signature(core_moe.permute.__wrapped__)
    expected = object()
    with patch.object(core_moe.permute, "__wrapped__", return_value=expected) as original:
        assert musa_moe.permute(**arguments) is expected

    original.assert_called_once()
    forwarded = signature.bind(*original.call_args.args, **original.call_args.kwargs).arguments
    assert forwarded.keys() == arguments.keys()
    for name, value in arguments.items():
        assert forwarded[name] is value


_OVERRIDE_CASES = [
    pytest.param(core_moe, musa_moe, "permute", id="permute"),
    pytest.param(core_dtensor, musa_dtensor, "uneven_dtensor_to_full_tensor", id="uneven-dtensor"),
]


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


@pytest.mark.parametrize("core_module,plugin_module,function_name", _OVERRIDE_CASES)
@pytest.mark.parametrize("selector", ["explicit", "inferred"])
def test_core_dispatches_to_registered_musa_override(
    monkeypatch, isolated_override_registry, core_module, plugin_module, function_name, selector
):
    if selector == "explicit":
        monkeypatch.setenv("MG_FL_PREFER", "musa")
        platform_name = "cuda"
    else:
        monkeypatch.delenv("MG_FL_PREFER", raising=False)
        platform_name = "musa"
    monkeypatch.setattr(
        platform_manager, "cur_platform", SimpleNamespace(platform_name=lambda: platform_name)
    )
    method_key = f"{core_module.__name__.rsplit('.', 1)[-1]}.{function_name}"
    assert decorators._lazy_registry[method_key]["musa"] == (
        f"{plugin_module.__name__}.{function_name}"
    )
    expected = object()
    implementation = Mock(return_value=expected)
    monkeypatch.setattr(plugin_module, function_name, implementation)
    core_function = getattr(core_module, function_name)
    arguments = (object(), object()) if function_name == "permute" else (object(),)

    assert core_function(*arguments) is expected

    implementation.assert_called_once_with(*arguments)
    assert decorators._plugin_impl_cache[core_function.__wrapped__] is implementation


@pytest.mark.parametrize("core_module,plugin_module,function_name", _OVERRIDE_CASES)
@pytest.mark.parametrize("platform_name", ["cpu", "cuda", "npu"])
def test_non_musa_platform_keeps_core_implementation(
    monkeypatch,
    isolated_override_registry,
    core_module,
    plugin_module,
    function_name,
    platform_name,
):
    monkeypatch.delenv("MG_FL_PREFER", raising=False)
    monkeypatch.setattr(
        platform_manager, "cur_platform", SimpleNamespace(platform_name=lambda: platform_name)
    )
    method_key = f"{core_module.__name__.rsplit('.', 1)[-1]}.{function_name}"
    assert "musa" in decorators._lazy_registry[method_key]
    implementation = Mock(
        side_effect=AssertionError("MUSA implementation selected on another platform")
    )
    monkeypatch.setattr(plugin_module, function_name, implementation)

    assert decorators.get_override_method(method_key) is None

    implementation.assert_not_called()
    assert method_key not in decorators._plugin_registry


class _FakeMusaTensor:
    """CPU-backed tensor stand-in that reports a MUSA device for CPU-only CI."""

    def __init__(self, data):
        self.data = data
        self.device = SimpleNamespace(type="musa")
        self.shape = data.shape

    def size(self, dim=None):
        return self.data.size() if dim is None else self.data.size(dim)

    def index_select(self, dim, index):
        return self.data.index_select(dim, index)

    def new_zeros(self, shape):
        return _FakeMusaTensor(torch.zeros(shape, dtype=self.data.dtype))

    def new_empty(self, shape):
        return _FakeMusaTensor(torch.empty(shape, dtype=self.data.dtype))

    def copy_(self, other):
        self.data.copy_(other.data if isinstance(other, _FakeMusaTensor) else other)
        return self

    def __getitem__(self, item):
        return _FakeMusaTensor(self.data[item])


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("1", True),
        ("true", True),
        (" TRUE ", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
        ("off", False),
    ],
)
def test_env_flag(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("TEST_MUSA_FLAG", raising=False)
    else:
        monkeypatch.setenv("TEST_MUSA_FLAG", value)
    assert musa_env.env_flag("TEST_MUSA_FLAG") is expected
    assert musa_env.env_flag("TEST_MUSA_FLAG", True) is (True if value is None else expected)


def test_s5000_moe_profile(monkeypatch):
    for name in (
        "MG_FL_MUSA_PROFILE",
        "FLAGSCALE_MUSA_GDN_IMPL",
        "MG_FL_MUSA_S5000_OPT",
        "MG_FL_MUSA_GDN_IMPL",
        "MG_FL_MUSA_MOE_DEDUP_A2A",
        "MG_FL_MUSA_CE_IMPL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MG_FL_MUSA_S5000_OPT", "1")
    assert not musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_CE_IMPL") is None
    monkeypatch.delenv("MG_FL_MUSA_S5000_OPT")
    monkeypatch.setenv("MG_FL_MUSA_PROFILE", "s5000_moe")
    assert musa_env.s5000_opt_enabled()
    assert musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_CE_IMPL") == "fused_output"
    assert musa_env.option("MG_FL_MUSA_GDN_IMPL") == "fla"
    monkeypatch.setenv("MG_FL_MUSA_MOE_DEDUP_A2A", "0")
    monkeypatch.setenv("MG_FL_MUSA_GDN_IMPL", "torch")
    assert not musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_GDN_IMPL") == "torch"


def test_s5000_opt_enabled_reads_preset(monkeypatch):
    monkeypatch.delenv("MG_FL_MUSA_S5000_OPT", raising=False)
    assert musa_env.s5000_opt_enabled() is False
    monkeypatch.setenv("MG_FL_MUSA_S5000_OPT", "1")
    assert musa_env.s5000_opt_enabled() is True


@pytest.mark.parametrize(
    "sizes,order",
    [
        ([2, 3, 1], [2, 0, 1]),
        ([4], [0]),
        ([0, 2, 0, 1], [3, 1, 0, 2]),
        ([1, 1, 1, 1], [3, 2, 1, 0]),
    ],
)
def test_row_permutation_matches_split_cat(sizes, order):
    split_sizes = torch.tensor(sizes)
    sorted_idxs = torch.tensor(order)
    perm, inv = musa_moe._row_permutation(split_sizes, sorted_idxs)
    chunks = torch.split(torch.arange(sum(sizes)), sizes)
    expected = torch.cat([chunks[i] for i in order]).numpy()
    np.testing.assert_array_equal(perm, expected)
    np.testing.assert_array_equal(inv[perm], np.arange(sum(sizes)))


@pytest.mark.parametrize(
    "device_type,fused,with_probs",
    [("musa", True, False), ("musa", True, True), ("cpu", False, False), ("cpu", False, True)],
)
def test_sort_chunks_by_idxs_delegates_unmodified_paths(device_type, fused, with_probs):
    input_ = torch.arange(12, dtype=torch.float32).view(6, 2)
    probs = torch.arange(6, dtype=torch.float32)
    if device_type == "musa":
        input_ = _FakeMusaTensor(input_)
        probs = _FakeMusaTensor(probs)
    split_sizes = torch.tensor([2, 3, 1])
    sorted_idxs = torch.tensor([2, 0, 1])
    expected = object()
    with patch.object(
        core_moe.sort_chunks_by_idxs, "__wrapped__", return_value=expected
    ) as original:
        result = musa_moe.sort_chunks_by_idxs(
            input_, split_sizes, sorted_idxs, probs=probs if with_probs else None, fused=fused
        )

    assert result is expected
    original.assert_called_once_with(
        input_, split_sizes, sorted_idxs, probs=probs if with_probs else None, fused=fused
    )


def test_sort_chunks_by_idxs_musa_matches_reference(monkeypatch):
    input_ = torch.arange(12, dtype=torch.float32).view(6, 2)
    probs = torch.arange(6, dtype=torch.float32)
    split_sizes = torch.tensor([2, 3, 1])
    sorted_idxs = torch.tensor([2, 0, 1])
    monkeypatch.setattr(musa_moe, "_to_device", lambda arr, device: torch.from_numpy(arr))

    output, permuted_probs = musa_moe.sort_chunks_by_idxs(
        _FakeMusaTensor(input_), split_sizes, sorted_idxs, probs=_FakeMusaTensor(probs)
    )
    expected_output, expected_probs = core_moe.sort_chunks_by_idxs.__wrapped__(
        input_, split_sizes, sorted_idxs, probs=probs
    )

    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(permuted_probs, expected_probs)


@pytest.mark.parametrize(
    "case",
    [
        "env_off",
        "fused",
        "drop_and_pad",
        "probs",
        "pad_offsets",
        "cpu_device",
        "zero_tokens",
        "non_uniform",
        "stale_routing_map",
        "mismatched_rows",
    ],
)
def test_unpermute_delegates_unsupported_paths(monkeypatch, case):
    monkeypatch.setenv("MG_FL_MUSA_MOE_GATHER_UNPERMUTE", "1")
    if case == "env_off":
        monkeypatch.delenv("MG_FL_MUSA_MOE_GATHER_UNPERMUTE")
    num_tokens, hidden = 4, 3
    tokens_data = torch.randn(8, hidden)
    sorted_indices = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    restore_shape = torch.Size([num_tokens, hidden])
    kwargs = {}
    if case == "fused":
        kwargs["fused"] = True
    elif case == "drop_and_pad":
        kwargs["drop_and_pad"] = True
    elif case == "probs":
        kwargs["probs"] = torch.randn(8)
        kwargs["routing_map"] = torch.ones(num_tokens, 2, dtype=torch.bool)
    elif case == "pad_offsets":
        kwargs["pad_offsets"] = torch.zeros(num_tokens, dtype=torch.long)
    elif case == "zero_tokens":
        tokens_data = torch.empty(0, hidden)
        sorted_indices = torch.zeros(0, dtype=torch.long)
        restore_shape = torch.Size([0, hidden])
    elif case in ("non_uniform", "stale_routing_map"):
        if case == "stale_routing_map":
            kwargs["routing_map"] = torch.ones(num_tokens, 2, dtype=torch.bool)
        sorted_indices = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3])
    elif case == "mismatched_rows":
        sorted_indices = torch.tensor([0, 1, 2, 3])
    tokens = tokens_data if case == "cpu_device" else _FakeMusaTensor(tokens_data)
    expected = object()
    with patch.object(core_moe.unpermute, "__wrapped__", return_value=expected) as original:
        result = musa_moe.unpermute(tokens, sorted_indices, restore_shape, **kwargs)

    assert result is expected
    original.assert_called_once()
    forwarded = original.call_args.kwargs
    assert forwarded["probs"] is kwargs.get("probs")
    assert forwarded["routing_map"] is kwargs.get("routing_map")
    assert forwarded["fused"] is kwargs.get("fused", False)
    assert forwarded["drop_and_pad"] is kwargs.get("drop_and_pad", False)
    assert forwarded["pad_offsets"] is kwargs.get("pad_offsets")


def test_unpermute_musa_gather_sum_path(monkeypatch):
    monkeypatch.setenv("MG_FL_MUSA_MOE_GATHER_UNPERMUTE", "1")
    tokens = _FakeMusaTensor(torch.randn(8, 3))
    sorted_indices = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    restore_shape = torch.Size([4, 3])
    routing_map = torch.ones(4, 2, dtype=torch.bool)
    expected = object()
    gather = Mock()
    gather.apply.return_value = expected
    monkeypatch.setattr(musa_moe, "_GatherSumUnpermute", gather)
    with patch.object(core_moe.unpermute, "__wrapped__", side_effect=AssertionError("delegated")):
        assert (
            musa_moe.unpermute(tokens, sorted_indices, restore_shape, routing_map=routing_map)
            is expected
        )
    gather.apply.assert_called_once_with(tokens, sorted_indices, 4)


def test_gather_sum_unpermute_matches_scatter_add():
    torch.manual_seed(0)
    num_tokens, topk, hidden = 5, 3, 4
    sorted_indices = torch.cat([torch.randperm(num_tokens) for _ in range(topk)])
    permuted = torch.randn(num_tokens * topk, hidden, requires_grad=True)
    restore_shape = torch.Size([num_tokens, hidden])

    actual = musa_moe._GatherSumUnpermute.apply(permuted, sorted_indices, num_tokens)
    expected = core_moe.unpermute.__wrapped__(permuted, sorted_indices, restore_shape)

    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    (actual_grad,) = torch.autograd.grad(actual, permuted, grad)
    (expected_grad,) = torch.autograd.grad(expected, permuted, grad)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_has_uniform_topk():
    num_tokens = 4
    uniform = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    non_uniform = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3])
    assert musa_moe._has_uniform_topk(uniform, num_tokens)
    assert not musa_moe._has_uniform_topk(non_uniform, num_tokens)
    assert not musa_moe._has_uniform_topk(torch.tensor([0, 1, 2, 4]), num_tokens)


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


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"MG_FL_MUSA_FUSED_ATTN_GATE": "1"},
        {"MG_FL_MUSA_FUSED_ATTN_GATE": "0"},
        {"MG_FL_MUSA_S5000_OPT": "1"},
        {"MG_FL_MUSA_S5000_OPT": "1", "MG_FL_MUSA_FUSED_ATTN_GATE": "0"},
    ],
)
def test_apply_output_gate_delegates_on_cpu(monkeypatch, env):
    for name in ("MG_FL_MUSA_FUSED_ATTN_GATE", "MG_FL_MUSA_S5000_OPT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    x = torch.randn(2, 3)
    gate = torch.randn(2, 3)
    module = object()
    expected = object()
    with patch.object(
        core_attention.Attention._apply_output_gate, "__wrapped__", return_value=expected
    ) as original:
        assert musa_attention.apply_output_gate(module, x, gate) is expected

    original.assert_called_once_with(module, x, gate)


@pytest.mark.parametrize(
    "env", [{"MG_FL_MUSA_FUSED_ATTN_GATE": "1"}, {"MG_FL_MUSA_S5000_OPT": "1"}]
)
def test_apply_output_gate_fuses_on_musa(monkeypatch, env):
    for name in ("MG_FL_MUSA_FUSED_ATTN_GATE", "MG_FL_MUSA_S5000_OPT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    x = SimpleNamespace(device=SimpleNamespace(type="musa"))
    gate = object()
    expected = object()
    fused = Mock()
    fused.apply.return_value = expected
    monkeypatch.setattr(musa_attention, "_triton", object())
    monkeypatch.setattr(musa_attention, "_FusedAttnOutputGate", fused)

    assert musa_attention.apply_output_gate(object(), x, gate) is expected
    fused.apply.assert_called_once_with(x, gate)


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


_MUSA_LAZY_OVERRIDES = {
    "parallel_state.initialize_model_parallel": (
        "megatron.plugin.mthreads.distributed.collectives.initialize_model_parallel"
    ),
    "moe_utils.sort_chunks_by_idxs": (
        "megatron.plugin.mthreads.transformer.moe.moe_utils.sort_chunks_by_idxs"
    ),
    "moe_utils.unpermute": "megatron.plugin.mthreads.transformer.moe.moe_utils.unpermute",
    "token_dispatcher.MoEAlltoAllTokenDispatcher": (
        "megatron.plugin.mthreads.transformer.moe.token_dispatcher."
        "MoEAlltoAllDedupTokenDispatcher"
    ),
    "fused_bias_swiglu.swiglu": "megatron.plugin.mthreads.fusions.fused_bias_swiglu.swiglu",
    "fused_bias_swiglu.bias_swiglu_impl": (
        "megatron.plugin.mthreads.fusions.fused_bias_swiglu.bias_swiglu_impl"
    ),
    "fused_bias_swiglu.weighted_bias_swiglu_impl": (
        "megatron.plugin.mthreads.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl"
    ),
    "fused_cross_entropy.fused_vocab_parallel_cross_entropy": (
        "megatron.plugin.mthreads.fusions.fused_cross_entropy." "fused_vocab_parallel_cross_entropy"
    ),
    "GPTModel._postprocess": (
        "megatron.plugin.mthreads.fusions.fused_cross_entropy.gpt_postprocess"
    ),
    "mappings._reduce_scatter_along_first_dim": (
        "megatron.plugin.mthreads.tensor_parallel.mappings._reduce_scatter_along_first_dim"
    ),
    "Attention._apply_output_gate": (
        "megatron.plugin.mthreads.transformer.attention.apply_output_gate"
    ),
}


@pytest.mark.parametrize("method_key,impl_path", _MUSA_LAZY_OVERRIDES.items())
def test_musa_lazy_override_registration(isolated_override_registry, method_key, impl_path):
    assert decorators._lazy_registry[method_key]["musa"] == impl_path


@pytest.mark.parametrize(
    "legacy,canonical",
    [
        ("FLAGSCALE_MUSA_GDN_IMPL", "MG_FL_MUSA_GDN_IMPL"),
        ("FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE", "MG_FL_MUSA_ATTN_RECOMPUTE_CACHE"),
        ("FLAGSCALE_PREALLOC_CPU_GRADS", "MG_FL_MUSA_PREALLOC_CPU_GRADS"),
    ],
)
def test_legacy_options_do_not_override_explicit_settings(monkeypatch, legacy, canonical):
    monkeypatch.setenv("MG_FL_MUSA_PROFILE", "s5000_moe")
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.setenv(legacy, "0")
    assert musa_env.option(canonical) == "0"
    monkeypatch.setenv(canonical, "1")
    assert musa_env.option(canonical) == "1"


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
