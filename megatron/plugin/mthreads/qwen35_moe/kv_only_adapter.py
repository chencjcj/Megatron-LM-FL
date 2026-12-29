# Copyright (c) 2026, BAAI. All rights reserved.
"""Benchmark only: change TP4 QKV layout in memory before optimizer reload.

For release v3, BF16, TP4/PP2/EP8 gated Qwen35. No state export, optimizer
resume, or persistent checkpoint edits. Install before training setup.
"""
import os
from types import MethodType

import torch

from .kv_only_tp4 import pair_group, repack, split_local


def adapt_layer(layer, pair):
    from megatron.core.typed_torch import apply_module

    cfg = layer.config
    weight = layer.linear_qkv.weight
    if (
        weight.shape != (4352, 3072)
        or weight.dtype != torch.bfloat16
        or layer.world_size != 4
        or not cfg.attention_output_gate
        or cfg.num_query_groups != 2
        or cfg.num_attention_heads != 32
        or cfg.kv_channels != 256
        or cfg.qk_layernorm_hidden_dim
        or cfg.test_mode
        or cfg.add_bias_linear
        or cfg.fp8
        or cfg.fp4
        or not cfg.sequence_parallel
        or getattr(layer, "_kv_repacked", False)
    ):
        raise RuntimeError("Unvalidated QKV layout or configuration")
    with torch.no_grad():
        mapped = repack(weight, pair)
        if not torch.equal(repack(mapped, pair, reverse=True), weight):
            raise RuntimeError("QKV round-trip mismatch")
        weight.copy_(mapped)

    def get_qkv(self, hidden_states, key_value_states=None, output_gate=False, split_qkv=True):
        if not self.training or not output_gate or not split_qkv or key_value_states is not None:
            raise RuntimeError("Cannot use a standard projection on a repacked shard")
        projection, bias = apply_module(self.linear_qkv)(hidden_states)
        if bias is not None:
            raise RuntimeError("Unexpected QKV bias")
        q, k, v, gate = split_local(projection, pair)
        if self.q_layernorm is not None:
            q = apply_module(self.q_layernorm)(q)
        if self.k_layernorm is not None:
            k = apply_module(self.k_layernorm)(k)
        return q, k, v, gate

    layer.get_query_key_value_tensors = MethodType(get_qkv, layer)
    if os.getenv("FLAGSCALE_MUSA_TEFL_PACKED_FLA") == "1":
        from transformer_engine.pytorch.attention import s5000_packed_fla

        from megatron.core.transformer.enums import AttnMaskType

        def packed_forward(
            self,
            q,
            k,
            v,
            attention_mask,
            *,
            attn_mask_type,
            attention_bias=None,
            packed_seq_params=None,
        ):
            pack = packed_seq_params
            if (
                not self.training
                or cfg.attention_dropout != 0
                or cfg.context_parallel_size != 1
                or attention_mask is not None
                or attention_bias is not None
                or attn_mask_type not in (AttnMaskType.causal, AttnMaskType.padding_causal)
                or pack is None
                or pack.qkv_format != "thd"
                or q.ndim != 3
                or q.size(-1) != 256
                or q.size(0) != k.size(0)
                or not torch.equal(pack.cu_seqlens_q, pack.cu_seqlens_kv)
            ):
                raise RuntimeError("Expected 122B causal packed SFT attention")
            return s5000_packed_fla(q, k, v, pack.cu_seqlens_q, cfg.softmax_scale).flatten(1)

        layer.core_attention.forward = MethodType(packed_forward, layer.core_attention)
    layer._kv_repacked = True


def repack_attention(models, attention_type):
    """Repack only the caller's validated attention class before master weights are built."""
    from megatron.core import parallel_state as ps

    layers = [m for model in models for m in model.modules() if isinstance(m, attention_type)]
    if len(layers) != 6:
        raise RuntimeError(f"Expected six full-attention layers per stage; found {len(layers)}")
    pair = pair_group(ps.get_tensor_model_parallel_group())
    for layer in layers:
        adapt_layer(layer, pair)
