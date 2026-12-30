# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA moe plugin regression tests."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from megatron.core.transformer.moe import moe_utils as core_moe
from megatron.plugin import decorators
from megatron.plugin.mthreads.transformer.moe import moe_utils as musa_moe
from tests.unit_tests.mthreads_helpers import _FakeMusaTensor

_MUSA_LAZY_OVERRIDES = {
    "moe_utils.sort_chunks_by_idxs": (
        "megatron.plugin.mthreads.transformer.moe.moe_utils.sort_chunks_by_idxs"
    ),
    "moe_utils.unpermute": "megatron.plugin.mthreads.transformer.moe.moe_utils.unpermute",
    "token_dispatcher.MoEAlltoAllTokenDispatcher": (
        "megatron.plugin.mthreads.transformer.moe.token_dispatcher."
        "MoEAlltoAllDedupTokenDispatcher"
    ),
}


@pytest.mark.parametrize("method_key,impl_path", _MUSA_LAZY_OVERRIDES.items())
def test_musa_lazy_override_registration(method_key, impl_path):
    assert decorators._lazy_registry[method_key]["musa"] == impl_path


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
