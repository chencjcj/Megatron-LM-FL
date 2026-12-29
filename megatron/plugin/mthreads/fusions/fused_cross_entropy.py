# Copyright (c) 2026, BAAI. All rights reserved.
"""Memory-lean vocab-parallel cross entropy overrides for MUSA.

Selected via ``FLAGSCALE_MUSA_CE_IMPL``:
- ``native`` (default): delegate to Megatron's core cross entropy.
- ``triton``: one-pass Triton vocab-parallel CE (saves bf16 logits + 2 fp32
  stats per token instead of fp32 softmax). Backward always uses separate
  gradient storage. The legacy ``FLAGSCALE_MUSA_CE_INPLACE=1`` is ignored with
  a warning because overwriting saved logits breaks retained graphs.
- ``fused_output``: row-chunked output projection + Triton CE via
  ``GPTModel._postprocess``'s ``output_processor`` hook (plus Triton CE for
  MTP heads / non-output-processor paths). Chunk size in rows via
  ``FLAGSCALE_MUSA_CE_CHUNK_ROWS`` (default 2048).
"""

import os
import warnings

import torch
import torch.distributed as dist

from megatron.core.fusions import fused_cross_entropy
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.plugin.mthreads._env import env_flag

_BLOCK = 4096

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _ce_fwd_kernel(
        logits_ptr,
        target_ptr,
        max_ptr,
        sum_ptr,
        pred_ptr,
        stride,
        n_cols,
        vocab_start,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = logits_ptr + row * stride
        m = tl.full([BLOCK], float("-inf"), tl.float32)
        s = tl.zeros([BLOCK], tl.float32)
        for off in range(0, n_cols, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x = tl.load(base + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, x)
            # Lanes still at -inf contribute 0; avoid (-inf) - (-inf).
            s = s * tl.where(m_new == float("-inf"), 0.0, tl.exp(m - m_new)) + tl.where(
                x == float("-inf"), 0.0, tl.exp(x - m_new)
            )
            m = m_new
        row_max = tl.max(m, axis=0)
        row_sum = tl.sum(tl.where(m == float("-inf"), 0.0, s * tl.exp(m - row_max)), axis=0)
        t = tl.load(target_ptr + row) - vocab_start
        in_range = (t >= 0) & (t < n_cols)
        pred = tl.load(base + tl.where(in_range, t, 0)).to(tl.float32)
        tl.store(max_ptr + row, row_max)
        tl.store(sum_ptr + row, row_sum)
        tl.store(pred_ptr + row, tl.where(in_range, pred, float("nan")))

    @_triton.jit
    def _ce_bwd_kernel(
        logits_ptr,
        grad_in_ptr,
        target_ptr,
        max_ptr,
        sum_ptr,
        gout_ptr,
        logits_stride,
        grad_stride,
        n_cols,
        vocab_start,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=0.0).to(tl.float32)
        mx = tl.load(max_ptr + row)
        inv_sum = 1.0 / tl.load(sum_ptr + row)
        g = tl.load(gout_ptr + row).to(tl.float32)
        t = tl.load(target_ptr + row) - vocab_start
        p = tl.exp(x - mx) * inv_sum
        p = p - tl.where(cols == t, 1.0, 0.0)
        tl.store(
            grad_in_ptr + row * grad_stride + cols,
            (p * g).to(grad_in_ptr.dtype.element_ty),
            mask=mask,
        )

except Exception:
    _triton = None


def _get_ce_impl() -> str:
    impl = os.environ.get("FLAGSCALE_MUSA_CE_IMPL", "").strip().lower()
    if not impl:
        return "native"
    if impl not in ("native", "triton", "fused_output"):
        raise ValueError(
            f"FLAGSCALE_MUSA_CE_IMPL={impl!r}; expected one of 'native', 'triton', 'fused_output'"
        )
    return impl


def _get_ce_chunk_rows() -> int:
    value = os.environ.get("FLAGSCALE_MUSA_CE_CHUNK_ROWS", "2048")
    try:
        rows = int(value)
    except ValueError:
        rows = 0
    if rows <= 0:
        raise ValueError(f"FLAGSCALE_MUSA_CE_CHUNK_ROWS={value!r}; expected a positive integer")
    return rows


class _TritonVocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group, inplace_grad):
        v = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.reshape(-1, v)
        if logits_2d.stride(-1) != 1:
            logits_2d = logits_2d.contiguous()
        target_1d = target.reshape(-1).contiguous()
        n = logits_2d.size(0)
        if target.numel() != n:
            raise ValueError("Expected one target per logits row")
        vocab_start = tp_group.rank() * v
        dev = logits_2d.device

        local_max = torch.empty(n, dtype=torch.float32, device=dev)
        local_sum = torch.empty(n, dtype=torch.float32, device=dev)
        pred = torch.empty(n, dtype=torch.float32, device=dev)
        _ce_fwd_kernel[(n,)](
            logits_2d,
            target_1d,
            local_max,
            local_sum,
            pred,
            logits_2d.stride(0),
            v,
            vocab_start,
            BLOCK=_BLOCK,
            num_warps=8,
        )
        global_max = local_max.clone()
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
        pred_sum = torch.stack(
            [
                torch.nan_to_num(pred - global_max, nan=0.0),
                local_sum * torch.exp(local_max - global_max),
            ]
        )
        dist.all_reduce(pred_sum, op=dist.ReduceOp.SUM, group=tp_group)
        predicted_logits, sum_exp_logits = pred_sum[0], pred_sum[1]
        loss = torch.log(sum_exp_logits) - predicted_logits

        ctx.shape = vocab_parallel_logits.shape
        ctx.vocab_start = vocab_start
        if inplace_grad:
            warnings.warn(
                "FLAGSCALE_MUSA_CE_INPLACE is no longer supported; using separate gradient "
                "storage to preserve logits for retained graphs and other consumers.",
                FutureWarning,
                stacklevel=2,
            )
        ctx.save_for_backward(logits_2d, target_1d, global_max, sum_exp_logits)
        return loss.view_as(target)

    @staticmethod
    def backward(ctx, grad_output):
        logits_2d, target_1d, global_max, sum_exp = ctx.saved_tensors
        n, v = logits_2d.shape
        grad_1d = grad_output.reshape(-1).contiguous()
        # Saved logits may be shared with other branches or reused by retained graphs.
        grad_input = torch.empty_like(logits_2d)
        _ce_bwd_kernel[(n, _triton.cdiv(v, _BLOCK))](
            logits_2d,
            grad_input,
            target_1d,
            global_max,
            sum_exp,
            grad_1d,
            logits_2d.stride(0),
            grad_input.stride(0),
            v,
            ctx.vocab_start,
            BLOCK=_BLOCK,
            num_warps=8,
        )
        return grad_input.view(ctx.shape), None, None, None


class _FusedOutputCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, tp_group, rows):
        n, v = hidden.size(0), weight.size(0)
        if target.numel() != n:
            raise ValueError("Expected one target per hidden row")
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise ValueError("Expected a positive integer CE chunk size")
        tp_rank = tp_group.rank() if tp_group is not None else 0
        vocab_start = tp_rank * v
        dev = hidden.device
        gmax = torch.empty(n, dtype=torch.float32, device=dev)
        gsum = torch.empty(n, dtype=torch.float32, device=dev)
        loss = torch.empty(n, dtype=torch.float32, device=dev)
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        for s in range(0, n, rows):
            e = min(n, s + rows)
            logits = hidden[s:e] @ weight.t()
            m = e - s
            lmax = torch.empty(m, dtype=torch.float32, device=dev)
            lsum = torch.empty(m, dtype=torch.float32, device=dev)
            pred = torch.empty(m, dtype=torch.float32, device=dev)
            _ce_fwd_kernel[(m,)](
                logits,
                target[s:e],
                lmax,
                lsum,
                pred,
                logits.stride(0),
                v,
                vocab_start,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            del logits
            mx = lmax.clone()
            if tp_size > 1:
                dist.all_reduce(mx, op=dist.ReduceOp.MAX, group=tp_group)
            ps = torch.stack([torch.nan_to_num(pred - mx, nan=0.0), lsum * torch.exp(lmax - mx)])
            if tp_size > 1:
                dist.all_reduce(ps, op=dist.ReduceOp.SUM, group=tp_group)
            gmax[s:e] = mx
            gsum[s:e] = ps[1]
            loss[s:e] = torch.log(ps[1]) - ps[0]
        ctx.save_for_backward(hidden, weight, target, gmax, gsum)
        ctx.rows, ctx.vocab_start = rows, vocab_start
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, weight, target, gmax, gsum = ctx.saved_tensors
        n, v = hidden.size(0), weight.size(0)
        grad_loss = grad_loss.contiguous()
        dh = torch.empty_like(hidden)
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        for s in range(0, n, ctx.rows):
            e = min(n, s + ctx.rows)
            logits = hidden[s:e] @ weight.t()
            _ce_bwd_kernel[(e - s, _triton.cdiv(v, _BLOCK))](
                logits,
                logits,
                target[s:e],
                gmax[s:e],
                gsum[s:e],
                grad_loss[s:e],
                logits.stride(0),
                logits.stride(0),
                v,
                ctx.vocab_start,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            torch.matmul(logits, weight, out=dh[s:e])
            dw.add_(logits.t() @ hidden[s:e])
            del logits
        return dh, dw.to(weight.dtype), None, None, None


def fused_vocab_parallel_cross_entropy(
    vocab_parallel_logits: torch.Tensor, target: torch.Tensor, tp_group
) -> torch.Tensor:
    """MUSA override for ``fused_cross_entropy.fused_vocab_parallel_cross_entropy``."""
    impl = _get_ce_impl()
    if (
        impl in ("triton", "fused_output")
        and _triton is not None
        and vocab_parallel_logits.device.type == "musa"
    ):
        inplace = env_flag("FLAGSCALE_MUSA_CE_INPLACE", False)
        return _TritonVocabParallelCrossEntropy.apply(
            vocab_parallel_logits, target, tp_group, inplace
        )
    return fused_cross_entropy.fused_vocab_parallel_cross_entropy.__wrapped__(
        vocab_parallel_logits, target, tp_group
    )


def _make_fused_output_ce_processor(chunk_rows: int):
    def _fused_output_ce_processor(
        hidden_states, output_layer, output_weight, labels, compute_language_model_loss, config, **_
    ):
        weight = output_weight if output_weight is not None else output_layer.weight
        tp_group = getattr(output_layer, "tp_group", None)
        if getattr(output_layer, "sequence_parallel", False):
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=True, group=tp_group
            )
        elif tp_group is not None and dist.get_world_size(tp_group) > 1:
            hidden_states = copy_to_tensor_model_parallel_region(hidden_states, group=tp_group)
        s, b, h = hidden_states.shape
        target = labels.transpose(0, 1).reshape(-1).contiguous()
        loss = _FusedOutputCE.apply(
            hidden_states.reshape(s * b, h), weight, target, tp_group, chunk_rows
        )
        return loss.view(s, b).transpose(0, 1).contiguous()

    return _fused_output_ce_processor


def gpt_postprocess(self, *args, **kwargs):
    """MUSA override for ``GPTModel._postprocess`` supporting row-chunked fused output CE."""
    if (
        _get_ce_impl() == "fused_output"
        and _triton is not None
        and kwargs.get("labels") is not None
        and kwargs.get("output_processor") is None
        and kwargs.get("inference_context") is None
        and self.training
        # The custom projection bypasses ColumnParallelLinear, so it cannot
        # populate pipeline drain buffers or honor a gathered-output request.
        and not getattr(self.config, "defer_embedding_wgrad_compute", False)
        and not kwargs.get("runtime_gather_output")
        and not getattr(self.config, "use_mup", False)
    ):
        kwargs["output_processor"] = _make_fused_output_ce_processor(_get_ce_chunk_rows())
    return GPTModel._postprocess.__wrapped__(self, *args, **kwargs)
