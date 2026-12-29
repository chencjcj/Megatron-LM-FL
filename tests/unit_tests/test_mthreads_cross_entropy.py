# Copyright (c) 2026, BAAI. All rights reserved.
"""Regression tests for MUSA Triton cross entropy."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.plugin.mthreads.fusions import fused_cross_entropy as ce
from megatron.plugin.platform import get_platform
from tests.unit_tests.test_utilities import Utils, get_current_device


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "bad", ""])
def test_invalid_ce_chunk_rows(monkeypatch, value):
    monkeypatch.setenv("FLAGSCALE_MUSA_CE_CHUNK_ROWS", value)
    with pytest.raises(ValueError, match="FLAGSCALE_MUSA_CE_CHUNK_ROWS.*positive integer"):
        ce._get_ce_chunk_rows()


def test_ce_chunk_rows(monkeypatch):
    monkeypatch.delenv("FLAGSCALE_MUSA_CE_CHUNK_ROWS", raising=False)
    assert ce._get_ce_chunk_rows() == 2048
    monkeypatch.setenv("FLAGSCALE_MUSA_CE_CHUNK_ROWS", "1")
    assert ce._get_ce_chunk_rows() == 1


def test_ce_requires_one_target_per_row():
    hidden = torch.empty(3, 5)
    target = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="one target per logits row"):
        ce._TritonVocabParallelCrossEntropy.apply(hidden, target, None, False)
    with pytest.raises(ValueError, match="one target per hidden row"):
        ce._FusedOutputCE.apply(hidden, torch.empty(7, 5), target, None, 2)


@pytest.mark.parametrize("rows", [0, -1, 1.5, True])
def test_fused_output_rejects_invalid_chunk_size(rows):
    with pytest.raises(ValueError, match="positive integer CE chunk size"):
        ce._FusedOutputCE.apply(torch.empty(3, 5), torch.empty(7, 5), torch.zeros(3), None, rows)


@pytest.fixture
def cpu_ce_kernels(monkeypatch):
    """Exercise the real autograd wrapper with CPU stand-ins, not Triton numerics."""

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, grid):
            return self.function

    def forward(logits, target, maximum, total, predicted, stride, v, start, **kwargs):
        maximum.copy_(logits.max(dim=-1).values)
        total.copy_((logits - maximum[:, None]).exp().sum(dim=-1))
        predicted.copy_(logits.gather(1, target[:, None]).squeeze(1))

    def backward(logits, grad, target, maximum, total, gout, xs, gs, v, start, **kwargs):
        assert xs == logits.stride(0)
        assert gs == grad.stride(0)
        probabilities = (logits - maximum[:, None]).exp() / total[:, None]
        probabilities[torch.arange(logits.size(0)), target] -= 1
        grad.copy_(probabilities * gout[:, None])

    monkeypatch.setattr(ce, "_ce_fwd_kernel", Kernel(forward), raising=False)
    monkeypatch.setattr(ce, "_ce_bwd_kernel", Kernel(backward), raising=False)
    monkeypatch.setattr(ce, "_triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b))
    monkeypatch.setattr(ce.dist, "all_reduce", lambda *args, **kwargs: None)
    return SimpleNamespace(rank=lambda: 0)


@pytest.mark.parametrize("legacy_inplace", [False, True])
def test_ce_preserves_logits_and_retained_graph(cpu_ce_kernels, legacy_inplace):
    original = torch.randn(4, 9, generator=torch.Generator().manual_seed(123))
    logits = original.clone().requires_grad_()
    target = torch.tensor([0, 3, 5, 8])
    # This branch saves the same storage and needs its original values in backward.
    auxiliary = logits.square().sum()
    warning = pytest.warns(FutureWarning, match="CE_INPLACE") if legacy_inplace else nullcontext()
    with warning:
        loss = ce._TritonVocabParallelCrossEntropy.apply(
            logits, target, cpu_ce_kernels, legacy_inplace
        )
    reference = original.clone().requires_grad_()
    expected = F.cross_entropy(reference, target, reduction="sum") + reference.square().sum()
    expected.backward()
    loss.sum().backward(retain_graph=True)
    torch.testing.assert_close(logits.detach(), original, rtol=0, atol=0)
    # Reuse both the CE graph and the other consumer after the first CE backward.
    logits.grad = None
    (loss.sum() + auxiliary).backward()
    torch.testing.assert_close(logits.grad, reference.grad)
    torch.testing.assert_close(logits.detach(), original, rtol=0, atol=0)


def test_fused_output_retained_graph_cpu(cpu_ce_kernels):
    generator = torch.Generator().manual_seed(456)
    hidden = torch.randn(5, 4, generator=generator, requires_grad=True)
    weight = torch.randn(9, 4, generator=generator, requires_grad=True)
    target = torch.arange(5)
    expected = F.cross_entropy(hidden @ weight.t(), target, reduction="sum")
    expected_gradients = torch.autograd.grad(expected, (hidden, weight))
    actual = ce._FusedOutputCE.apply(hidden, weight, target, None, 2).sum()
    # Recomputed chunk logits are private scratch buffers; they may be overwritten.
    for retain_graph in (True, False):
        actual_gradients = torch.autograd.grad(actual, (hidden, weight), retain_graph=retain_graph)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.fixture(scope="session")
def musa_device():
    platform = get_platform()
    if platform.platform_name() != "musa" or ce._triton is None:
        pytest.skip("Requires MUSA and Triton")
    owned = not torch.distributed.is_initialized()
    Utils.initialize_distributed()
    try:
        yield get_current_device()
    finally:
        if owned and torch.distributed.is_initialized():
            platform.synchronize()
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "layout,inplace", [("padded", False), ("padded", True), ("expanded", True)]
)
def test_triton_ce_strided_logits(musa_device, monkeypatch, layout, inplace):
    monkeypatch.setenv("FLAGSCALE_MUSA_CE_IMPL", "triton")
    monkeypatch.setenv("FLAGSCALE_MUSA_CE_INPLACE", str(int(inplace)))
    group = torch.distributed.group.WORLD
    v = ce._BLOCK + 7
    n = 5
    full_vocab = v * group.size()
    full = torch.randn(n, full_vocab, generator=torch.Generator().manual_seed(123))
    if layout == "expanded":
        full = full[:1].expand(n, -1)
    full.requires_grad_()
    local = full.detach().chunk(group.size(), dim=1)[group.rank()]
    if layout == "expanded":
        logits = local[:1].to(musa_device).expand(n, -1)
    else:
        logits = F.pad(local, (0, 13)).to(musa_device)[:, :v]
    assert logits.stride(0) != torch.empty_like(logits).stride(0)
    logits.requires_grad_()
    target = torch.tensor([0, v - 1, full_vocab - 1, 7, 42])
    grad = torch.linspace(-1, 1, n)
    expected = F.cross_entropy(full, target, reduction="none")
    expected.backward(grad)
    warning = pytest.warns(FutureWarning, match="CE_INPLACE") if inplace else nullcontext()
    before = logits.detach().clone()
    with warning:
        actual = ce.fused_vocab_parallel_cross_entropy(logits, target.to(musa_device), group)
    actual.backward(grad.to(musa_device), retain_graph=True)
    torch.testing.assert_close(actual.cpu(), expected)
    expected_grad = full.grad.chunk(group.size(), dim=1)[group.rank()]
    torch.testing.assert_close(logits.grad.cpu(), expected_grad)
    torch.testing.assert_close(logits.detach(), before, rtol=0, atol=0)
    logits.grad = None
    actual.backward(grad.to(musa_device))
    torch.testing.assert_close(logits.grad.cpu(), expected_grad)
    torch.testing.assert_close(logits.detach(), before, rtol=0, atol=0)


def test_fused_output_ce_partial_chunk(musa_device):
    generator = torch.Generator().manual_seed(123)
    hidden = torch.randn(5, 16, generator=generator, requires_grad=True)
    weight = torch.randn(23, 16, generator=generator, requires_grad=True)
    target = torch.arange(5)
    expected = F.cross_entropy(hidden @ weight.t(), target, reduction="none")
    expected.sum().backward()
    h = hidden.detach().to(musa_device).requires_grad_()
    w = weight.detach().to(musa_device).requires_grad_()
    actual = ce._FusedOutputCE.apply(h, w, target.to(musa_device), None, 2)
    actual.sum().backward()
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(h.grad.cpu(), hidden.grad)
    torch.testing.assert_close(w.grad.cpu(), weight.grad)


@pytest.mark.parametrize("deferred,gather", [(True, False), (False, True), (False, False)])
def test_fused_output_respects_pipeline_contract(monkeypatch, deferred, gather):
    monkeypatch.setenv("FLAGSCALE_MUSA_CE_IMPL", "fused_output")
    monkeypatch.setattr(ce, "_triton", object())
    monkeypatch.setattr(ce.GPTModel._postprocess, "__wrapped__", lambda self, **kw: kw)
    model = SimpleNamespace(
        training=True, config=SimpleNamespace(defer_embedding_wgrad_compute=deferred)
    )
    result = ce.gpt_postprocess(model, labels=object(), runtime_gather_output=gather)
    assert ("output_processor" in result) == (not deferred and not gather)


def test_direct_musa_swiglu_autograd(musa_device, monkeypatch):
    from megatron.plugin.mthreads.fusions import fused_bias_swiglu

    monkeypatch.setenv("FLAGSCALE_MUSA_TRITON_SWIGLU", "1")
    x = torch.randn(3, 2, 66, generator=torch.Generator().manual_seed(42), requires_grad=True)
    a, b = x.chunk(2, dim=-1)
    expected = F.silu(a) * b
    expected.sum().backward()
    y = x.detach().to(musa_device).requires_grad_()
    actual = fused_bias_swiglu.swiglu(y)
    actual.sum().backward()
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(y.grad.cpu(), x.grad)
