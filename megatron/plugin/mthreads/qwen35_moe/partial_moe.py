# Copyright (c) 2026, BAAI. All rights reserved.
"""One-layer BF16 checkpoint replay: differentiate the linear routed tail directly.
The real layer forward and post-MLP result are retained by reference (not copied).
The original checkpoint implementation still manages RNG and attention caches.
"""
import contextvars
import functools

import torch

from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl
from megatron.core.tensor_parallel.random import CheckpointFunction
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_layer import TransformerLayer

from .tail_vjp import tail_vjp

_scope = contextvars.ContextVar("terminal_mlp", default=None)
counts = [0, 0, 0]


class Tail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, shared, z, saved, splits, d, weights):
        if saved.shape != shared.shape or residual.shape != shared.shape or saved.dtype != z.dtype:
            raise RuntimeError("unexpected residual shape or dtype")
        ctx.save_for_backward(z, *weights)
        ctx.splits = splits
        ctx.dispatcher = d
        return saved.detach()

    @staticmethod
    def backward(ctx, dy):
        z, *weights = ctx.saved_tensors
        dz = tail_vjp(dy, z, weights, ctx.splits, ctx.dispatcher)
        counts[2] += 1
        return dy, dy, dz, None, None, None, None


def validate(layer):
    c = layer.config
    moe = layer.mlp
    experts = moe.experts
    d = moe.token_dispatcher
    if (
        type(layer) is not TransformerLayer
        or not isinstance(moe, MoELayer)
        or not isinstance(experts, TEGroupedMLP)
        or not layer.training
        or not layer.is_moe_layer
        or layer.hidden_dropout != 0
        or c.hidden_dropout != 0
        or c.fp32_residual_connection
        or c.recompute_granularity != "full"
        or c.recompute_method != "uniform"
        or c.recompute_num_layers != 1
        or c.fp8
        or c.fp4
        or c.add_bias_linear
        or c.moe_apply_probs_on_input
        or c.moe_shared_expert_overlap
        or c.moe_latent_size
        or c.delay_wgrad_compute
        or c.overlap_dispatch_backward_with_experts_wgrad
        or not c.gradient_accumulation_fusion
        or not c.bias_activation_fusion
        or not c.gated_linear_unit
        or c.activation_func is not torch.nn.functional.silu
        or c.use_te_activation_func
        or c.moe_mlp_glu_interleave_size is not None
        or c.activation_func_fp8_input_store
        or c.mlp_chunks_for_training != 1
        or c.log_moe_overload_factor
        or experts._with_fused_impl
        or experts.activation_recompute
        or layer.recompute_mlp
        or layer.recompute_pre_mlp_layernorm
        or layer.offload_mlp_norm
        or experts.offload_expert_fc1
        or experts.offload_moe_act
        or moe.moe_layer_recompute
        or moe.shared_experts_recompute
        or not moe.use_shared_expert
        or not d._dedup
        or not d._use_gather_sum
        or d.ep_size != 8
        or d.num_local_experts != 32
        or d.shared_experts is not None
        or not getattr(moe.shared_experts, "_local_shared_attached", False)
    ):
        raise RuntimeError("Unsupported layer for the one-layer terminal VJP")
    return [getattr(experts.linear_fc2, "weight" + str(i)) for i in range(32)]


def install(layers):
    targets = {id(l): validate(l) for l in layers}
    if not targets or getattr(CheckpointFunction, "_ep8_partial", False):
        raise RuntimeError("invalid patch registration")
    old_forward = CheckpointFunction.forward
    old_mlp = TransformerLayer._forward_mlp

    def forward(ctx, fn, distribute, *args):
        if distribute:
            raise RuntimeError("distributed saved activations unsupported")
        state = {}

        def run(*x):
            token = _scope.set(state)
            try:
                out = fn(*x)
                if "layer" in state:
                    value = out[0] if isinstance(out, tuple) else out
                    if not torch.is_grad_enabled():
                        if value is not state.pop("terminal"):
                            raise RuntimeError("MLP must end the checkpoint")
                        state["saved"] = value.detach()
                    elif "saved" in state:
                        raise RuntimeError("no matching recompute")
                return out
            finally:
                _scope.reset(token)

        return old_forward(ctx, run, distribute, *args)

    @functools.wraps(old_mlp)
    def mlp(self, hidden_states, inference_context=None, padding_mask=None, input_ids=None):
        if id(self) not in targets:
            return old_mlp(self, hidden_states, inference_context, padding_mask, input_ids)
        state = _scope.get()
        if state is None or inference_context is not None:
            raise RuntimeError("outside a training checkpoint")
        if not torch.is_grad_enabled():
            if set(state) - {"row"}:
                raise RuntimeError("expected one layer per checkpoint")
            out = old_mlp(self, hidden_states, inference_context, padding_mask, input_ids)
            state.update(layer=id(self), terminal=out)
            counts[0] += 1
            return out
        if state.get("layer") != id(self) or "saved" not in state:
            raise RuntimeError("no matching forward")
        saved = state.pop("saved")
        moe = self.mlp
        d = moe.token_dispatcher
        norm = self._forward_pre_mlp_layernorm(hidden_states)
        if not isinstance(norm, torch.Tensor):
            raise RuntimeError("unexpected fused residual")
        if padding_mask is not None:
            padding_mask = padding_mask.transpose(0, 1).bool()
        shared = moe.shared_experts_compute(norm)
        probs, mask = moe.route(norm, padding_mask, input_ids)
        u, v = moe.preprocess(norm, probs, mask)
        u, v = moe.dispatch(u, v)
        expert_input, c, prob = d.dispatch_postprocess(u, v)
        splits = c.tolist()
        mid, bias = moe.experts.linear_fc1(expert_input, splits)
        if bias is not None:
            raise RuntimeError("unexpected bias")
        z = weighted_bias_swiglu_impl(mid, None, prob.unsqueeze(-1), False)
        counts[1] += 1
        return Tail.apply(hidden_states, shared, z, saved, splits, d, targets[id(self)])

    TransformerLayer._forward_mlp = mlp
    CheckpointFunction.forward = staticmethod(forward)
    CheckpointFunction._ep8_partial = True

    def undo():
        TransformerLayer._forward_mlp = old_mlp
        CheckpointFunction.forward = staticmethod(old_forward)
        CheckpointFunction._ep8_partial = False

    return undo
