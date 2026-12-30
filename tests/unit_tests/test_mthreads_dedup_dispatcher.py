# Copyright (c) 2026, BAAI. All rights reserved.
"""Regression tests for rank-deduplicated dispatch and shared-expert input lifetime."""

from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from megatron.plugin.mthreads.transformer.moe.token_dispatcher import (
    MoEAlltoAllDedupTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
)
from megatron.plugin.platform import get_platform
from tests.unit_tests.test_utilities import Utils, get_current_device


class _SharedExpertProbe:
    """A differentiable shared expert that checks the dispatcher callback contract."""

    def __init__(self):
        self.events = []
        self.input = None

    def pre_forward_comm(self, hidden_states):
        assert self.input is None
        self.input = hidden_states
        self.events.append("pre")

    def wait_current_stream(self):
        assert self.input is not None
        self.events.append("wait")

    def linear_fc1_forward_and_act(self, dependency):
        assert self.input is not None
        self.events.append("fc1")

    def linear_fc2_forward(self, dependency):
        self.events.append("fc2")

    def post_forward_comm(self):
        self.events.append("post")

    def get_output(self):
        self.events.append("output")
        result = self.input * 0.25
        self.input = None
        return result


def test_dedup_disabled_delegates_preprocessing():
    dispatcher = object.__new__(MoEAlltoAllDedupTokenDispatcher)
    dispatcher._dedup = False
    dispatcher.shared_experts = Mock()
    inputs = (object(), object(), object())
    expected = object()
    with patch.object(
        MoEAlltoAllTokenDispatcher, "dispatch_preprocess", return_value=expected
    ) as base:
        assert dispatcher.dispatch_preprocess(*inputs) is expected
    base.assert_called_once_with(*inputs)
    dispatcher.shared_experts.pre_forward_comm.assert_not_called()


def test_shared_expert_is_initialized_before_dedup_collectives():
    dispatcher = object.__new__(MoEAlltoAllDedupTokenDispatcher)
    dispatcher._dedup = True
    dispatcher.shared_experts = _SharedExpertProbe()
    dispatcher.ep_size = 2
    dispatcher.num_local_experts = 2
    hidden = torch.randn(3, 1, 4, requires_grad=True)
    routing = torch.ones(3, 4, dtype=torch.bool)
    dispatcher.ep_group = object()

    def stop_after_initialization(*args, **kwargs):
        assert dispatcher.shared_experts.events == ["pre"]
        cached = dispatcher.shared_experts.input
        assert cached.shape == hidden.shape
        assert cached.data_ptr() == hidden.data_ptr()
        assert cached.requires_grad
        raise RuntimeError("metadata probe complete")

    with patch.object(dist, "all_gather_into_tensor", side_effect=stop_after_initialization):
        with pytest.raises(RuntimeError, match="metadata probe complete"):
            dispatcher.dispatch_preprocess(hidden, routing, torch.ones(3, 4))


@pytest.fixture(scope="session")
def distributed_group():
    """Clean up groups owned by this module, including runs without conftest."""
    platform = get_platform()
    if platform.platform_name() != "musa":
        pytest.skip("Requires MUSA collectives")
    owned = not dist.is_initialized()
    Utils.initialize_distributed()
    try:
        yield
    finally:
        if owned and dist.is_initialized():
            platform.synchronize()
            dist.barrier()
            dist.destroy_process_group()


@pytest.mark.parametrize("shared,compact", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("empty_rank", [False, True])
def test_dedup_distributed_values_and_gradients(shared, compact, empty_rank, distributed_group):
    """Compare a complete EP dispatch/combine with an unsharded linear-expert oracle.

    The shared-expert probe checks lifecycle and input gradients, not real stream
    overlap; real SharedExpertMLP overlap still needs an end-to-end training test.
    """
    platform = get_platform()
    if platform.platform_name() != "musa":
        pytest.skip("Requires MUSA collectives")
    Utils.initialize_distributed()
    world = dist.get_world_size()
    if world < 2:
        pytest.skip("Run with at least two torchrun workers")
    rank = dist.get_rank()
    device = get_current_device()
    local_experts = 2
    experts = world * local_experts
    dispatcher = object.__new__(MoEAlltoAllDedupTokenDispatcher)
    dispatcher._dedup = True
    dispatcher._use_gather_sum = compact
    if compact:
        from megatron.plugin.mthreads.transformer.moe import route_compaction

        dispatcher.route_compactor = route_compaction
    dispatcher._platform = platform
    dispatcher.ep_size = world
    dispatcher.ep_rank = rank
    dispatcher.ep_group = dist.group.WORLD
    dispatcher.num_experts = experts
    dispatcher.num_local_experts = local_experts
    dispatcher.local_expert_indices = list(range(rank * local_experts, (rank + 1) * local_experts))
    dispatcher.cuda_dtoh_stream = platform.Stream()
    dispatcher.use_nccl_stream = False
    dispatcher.shared_experts = _SharedExpertProbe() if shared else None
    # Route to both experts on each destination to actually exercise deduplication.
    routing = torch.ones(3, experts, dtype=torch.bool, device=device)
    if empty_rank:
        routing[:, -local_experts:] = False
    scales = torch.arange(1, experts + 1, device=device, dtype=torch.float32)
    for _ in range(2):
        hidden = (
            torch.arange(12, device=device, dtype=torch.float32).view(3, 1, 4) / 10 + rank
        ).requires_grad_()
        probs = torch.full((3, experts), 1 / experts, device=device, requires_grad=True)
        reference_hidden = hidden.detach().clone().requires_grad_()
        reference_probs = probs.detach().clone().requires_grad_()
        tokens, weights = dispatcher.dispatch_preprocess(hidden, routing, probs)
        tokens, weights = dispatcher.token_dispatch(tokens, weights)
        tokens, counts, weights = dispatcher.dispatch_postprocess(tokens, weights)
        local_scales = scales[rank * local_experts : (rank + 1) * local_experts]
        row_scales = torch.repeat_interleave(local_scales, counts.to(device))
        outputs = tokens * (weights * row_scales).unsqueeze(-1)
        outputs = dispatcher.combine_preprocess(outputs)
        outputs = dispatcher.token_combine(outputs)
        actual = dispatcher.combine_postprocess(outputs)
        factor = (reference_probs * routing * scales).sum(-1).view(3, 1, 1)
        expected = reference_hidden * (factor + (0.25 if shared else 0.0))
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(hidden.grad, reference_hidden.grad)
        torch.testing.assert_close(probs.grad, reference_probs.grad)
        if shared:
            assert dispatcher.shared_experts.events == [
                "pre",
                "wait",
                "fc1",
                "wait",
                "fc2",
                "post",
                "output",
            ]
            dispatcher.shared_experts.events.clear()
