# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA attention-gdn plugin regression tests."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer import attention as core_attention
from megatron.plugin import decorators
from megatron.plugin.mthreads.transformer import attention as musa_attention
from megatron.plugin.platform import get_platform

_MUSA_LAZY_OVERRIDES = {
    "Attention._apply_output_gate": (
        "megatron.plugin.mthreads.transformer.attention.apply_output_gate"
    )
}


@pytest.mark.parametrize("method_key,impl_path", _MUSA_LAZY_OVERRIDES.items())
def test_musa_lazy_override_registration(method_key, impl_path):
    assert decorators._lazy_registry[method_key]["musa"] == impl_path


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


@pytest.fixture
def device():
    platform = get_platform()
    if platform.platform_name() != "musa":
        pytest.skip("S5000 kernel checks require MUSA")
    from tests.unit_tests.test_utilities import Utils, get_current_device

    platform.set_device(Utils.rank % platform.device_count())
    return get_current_device()


@pytest.mark.parametrize("zero_centered", [False, True])
def test_gated_norm_strided_bf16(device, zero_centered):
    from megatron.core.fusions.fused_gated_norm import fused_gated_norm

    generator = torch.Generator().manual_seed(17)
    x, gate = [torch.randn(2, 4, 7, 128, generator=generator).bfloat16() for _ in range(2)]
    w = torch.randn(128, generator=generator)
    actual_args = [t.to(device).transpose(1, 2).requires_grad_() for t in (x, gate)]
    actual_args.append(w.to(device).requires_grad_())
    output = fused_gated_norm(*actual_args, eps=1e-6, zero_centered=zero_centered)
    x, gate, w = [t.detach().cpu().requires_grad_() for t in actual_args]
    norm = F.rms_norm(x.float(), (128,), w + int(zero_centered), 1e-6).bfloat16()
    expected = (norm.float() * F.silu(gate.float())).bfloat16()
    torch.testing.assert_close(output.cpu(), expected, rtol=0.016, atol=0.005)
    grads = torch.autograd.grad(output.float().sum(), actual_args)
    references = torch.autograd.grad(expected.float().sum(), (x, gate, w))
    for grad, ref in zip(grads, references):
        torch.testing.assert_close(grad.cpu(), ref, rtol=0.025, atol=0.035)


@pytest.mark.parametrize("packed", [False, True])
def test_s5000_causal_gqa(device, packed):
    """Compare fixed and ragged d=256 GQA forward and backward to independent CPU SDPA."""
    pytest.importorskip("fla.ops.attn.parallel")
    from megatron.plugin.mthreads.extensions.attention import _make_fla_fwd_bwd

    forward, backward = _make_fla_fwd_bwd(True)
    generator = torch.Generator().manual_seed(2026)
    bounds = [0, 79, 256] if packed else [0, 256]
    cu = torch.tensor(bounds, device=device) if packed else None
    inputs = [torch.randn((1, 256, h, 256), generator=generator).bfloat16() for h in (4, 2, 2)]
    q, k, v = [t.to(device) for t in inputs]
    grad = torch.randn(inputs[0].shape, generator=generator).bfloat16()
    out, lse = forward(q, k, v, None, None, 1 / 16, cu_seqlens=cu)
    grads = backward(q, k, v, out, None, lse, grad.to(device), scale=1 / 16, cu_seqlens=cu)[:3]
    ref = [x.float().requires_grad_() for x in inputs]
    pieces = []
    for start, end in zip(bounds, bounds[1:]):
        rq, rk, rv = [x[:, start:end].transpose(1, 2) for x in ref]
        pieces.append(
            F.scaled_dot_product_attention(
                rq, rk.repeat_interleave(2, dim=1), rv.repeat_interleave(2, dim=1), is_causal=True
            ).transpose(1, 2)
        )
    expected = torch.cat(pieces, dim=1)
    references = torch.autograd.grad(expected, ref, grad.float())
    for actual, oracle in zip([out, *grads], [expected, *references]):
        relative_error = (actual.float().cpu() - oracle).norm() / oracle.norm()
        assert relative_error.item() < 0.02
