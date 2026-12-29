# Copyright (c) 2026, BAAI. All rights reserved.
"""Regression coverage for the S5000 BF16 benchmark and its core dependencies."""

import pytest
import torch

from megatron.plugin.mthreads.qwen35_moe.placement import Placement
from megatron.plugin.platform import get_platform


def test_ep8_placement_exchange_and_route_gradients():
    generator = torch.Generator().manual_seed(42)
    slots = torch.randperm(256, generator=generator)
    placement = Placement.parse(slots.tolist())
    assert placement.inverse().inverse() == placement
    # Simulate all-to-all split sizes and rank order without requiring eight devices.
    plans = [placement.exchange_plan(r) for r in range(8)]
    sent = [
        torch.tensor(own).add(32 * r).split(sizes) for r, (own, sizes, _, _) in enumerate(plans)
    ]
    for rank, (_, _, recv, reorder) in enumerate(plans):
        chunks = [parts[rank] for parts in sent]
        assert list(map(len, chunks)) == recv
        torch.testing.assert_close(torch.cat(chunks)[reorder], slots.chunk(8)[rank])
    scores = torch.randn((5, 256), generator=generator, requires_grad=True)
    mask = scores.detach() > 0
    routed, values = placement.route(mask, scores, slots)
    (values * routed * slots).sum().backward()
    torch.testing.assert_close(scores.grad, (mask * torch.arange(256)).float())
    with pytest.raises(ValueError):
        Placement.parse([0] * 256)


@pytest.fixture
def device():
    platform = get_platform()
    if platform.platform_name() != "musa":
        pytest.skip("S5000 kernel checks require MUSA")
    from tests.unit_tests.test_utilities import Utils, get_current_device

    platform.set_device(Utils.rank % platform.device_count())
    return get_current_device()


def test_gdn_reuse_matches_fla(device, monkeypatch):
    """Compare the packed BF16 replay path to FLA recomputing its own intermediates."""
    fla = pytest.importorskip("fla")
    if fla.__version__ != "0.6.0":
        pytest.skip("Requires the 122B benchmark FLA 0.6.0 API")
    # The MTGPU backend aborts when autotuning two-warp dqkwg candidates.
    # Match the production guard on BOTH implementations and restore the tuner.
    import importlib

    from fla.ops.common import chunk_o

    from megatron.plugin.mthreads.qwen35_moe import reuse
    from megatron.plugin.mthreads.runtime_patches import gdn

    tuner = chunk_o.chunk_bwd_kernel_dqkwg
    while not hasattr(tuner, "configs"):
        tuner = tuner.fn
    monkeypatch.setattr(tuner, "configs", list(tuner.configs))
    if hasattr(tuner, "cache"):
        monkeypatch.setattr(tuner, "cache", {})
    gdn.drop_fla_autotune_configs(tuner, lambda cfg: cfg.num_warps < 4)

    chunk_fwd = importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd")
    for module in (chunk_fwd, reuse.source):
        monkeypatch.setattr(
            module, "chunk_gated_delta_rule_fwd_intra", module.chunk_gated_delta_rule_fwd_intra
        )
    gdn._install_unfused_kkt_solve(chunk_fwd, reuse.source)
    gen = torch.Generator().manual_seed(35)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().to(device)

    cu = torch.tensor([0, 64, 160], dtype=torch.long, device=device)
    inputs = [sample(1, 160, h, 128) for h in (4, 4, 16)]
    inputs += [-sample(1, 160, 16).float().abs(), sample(1, 160, 16).sigmoid()]
    dout = sample(1, 160, 16, 128)

    def run(implementation):
        monkeypatch.setattr(reuse.source, "ChunkGatedDeltaRuleFunction", implementation)
        xs = [x.detach().requires_grad_() for x in inputs]
        y, _ = reuse.source.chunk_gated_delta_rule(*xs, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        return (y, *torch.autograd.grad(y, xs, dout))

    before = reuse.Select.count
    expected = run(reuse.original)
    actual = run(reuse.Select)
    assert reuse.Select.count == before + 1
    for value, ref in zip(actual, expected):
        torch.testing.assert_close(value, ref, rtol=0.02, atol=0.01)
