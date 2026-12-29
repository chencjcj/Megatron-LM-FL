# Copyright (c) 2026, BAAI. All rights reserved.
"""Dependency-free contract tests for the explicit FLA unfused-path adapter."""

from types import SimpleNamespace

import pytest
import torch

from megatron.plugin.mthreads.runtime_patches.gdn import _install_unfused_kkt_solve


def _modules():
    events = []

    def original(k, v, g=None, beta=None, cu_seqlens=None, chunk_size=64, chunk_indices=None):
        events.append("original")
        return "original-result"

    def prepare_chunk_indices(cu_seqlens, chunk_size):
        events.append("indices")
        return "indices"

    def chunk_scaled_dot_kkt_fwd(k, g, beta, cu_seqlens, chunk_indices, chunk_size, output_dtype):
        assert chunk_indices == "indices"
        assert chunk_size == 64
        assert output_dtype == torch.float32
        events.append("kkt")
        return "kkt"

    def solve_tril(A, cu_seqlens, chunk_indices, output_dtype):
        assert A == "kkt"
        assert output_dtype == torch.bfloat16
        events.append("solve")
        return "inverse"

    def recompute_w_u_fwd(k, v, beta, A, g, cu_seqlens, chunk_indices):
        assert A == "inverse"
        events.append("recompute")
        return "w", "u"

    module = SimpleNamespace(
        chunk_gated_delta_rule_fwd_intra=original,
        prepare_chunk_indices=prepare_chunk_indices,
        chunk_scaled_dot_kkt_fwd=chunk_scaled_dot_kkt_fwd,
        solve_tril=solve_tril,
        recompute_w_u_fwd=recompute_w_u_fwd,
        IS_INTEL=False,
    )
    return module, SimpleNamespace(chunk_gated_delta_rule_fwd_intra=original), events


def test_unfused_adapter_preserves_hardware_identity_and_aliases():
    module, caller, events = _modules()
    _install_unfused_kkt_solve(module, caller)
    installed = module.chunk_gated_delta_rule_fwd_intra
    assert caller.chunk_gated_delta_rule_fwd_intra is installed
    assert module.IS_INTEL is False
    _install_unfused_kkt_solve(module, caller)
    assert module.chunk_gated_delta_rule_fwd_intra is installed
    key = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.bfloat16)
    assert installed(key, object(), cu_seqlens=object()) == ("w", "u", "inverse")
    assert events == ["indices", "kkt", "solve", "recompute"]


@pytest.mark.parametrize("device,chunk_size", [("cpu", 64), ("cuda", 64), ("musa", 32)])
def test_unfused_adapter_delegates_other_paths(device, chunk_size):
    module, caller, events = _modules()
    _install_unfused_kkt_solve(module, caller)
    key = SimpleNamespace(device=SimpleNamespace(type=device))
    assert (
        caller.chunk_gated_delta_rule_fwd_intra(key, object(), chunk_size=chunk_size)
        == "original-result"
    )
    assert events == ["original"]


@pytest.mark.parametrize("broken", ["signature", "alias", "missing"])
def test_unsupported_fla_does_not_partially_patch(broken):
    module, caller, _ = _modules()
    original = module.chunk_gated_delta_rule_fwd_intra
    if broken == "signature":
        module.solve_tril = lambda unexpected: None
    elif broken == "missing":
        del module.recompute_w_u_fwd
    else:
        caller.chunk_gated_delta_rule_fwd_intra = lambda: None
    caller_original = caller.chunk_gated_delta_rule_fwd_intra
    with pytest.raises(RuntimeError, match="Unsupported FLA"):
        _install_unfused_kkt_solve(module, caller)
    assert module.chunk_gated_delta_rule_fwd_intra is original
    assert caller.chunk_gated_delta_rule_fwd_intra is caller_original
    assert module.IS_INTEL is False
