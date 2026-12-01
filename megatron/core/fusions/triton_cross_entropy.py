# Copyright (c) BAAI Corporation.
"""Triton vocab-parallel cross entropy, and output projection fused with it.

``triton_vocab_parallel_cross_entropy`` has the contract of
``fused_vocab_parallel_cross_entropy``. It saves only the logits plus two fp32
values per token; forward reads the logits once (online max / sum-exp in fp32)
and backward reads them once and writes the grad. Collectives match the native
version (one MAX all-reduce, then one SUM all-reduce of [predicted_logit,
sum_exp]), so TP ranks issue the same sequence. Results equal the fp32
reference up to fp32 summation order.

``fused_output_cross_entropy`` (``TransformerConfig.fused_output_cross_entropy``)
never materializes the ``[tokens, vocab / tp]`` logits: forward computes
``h_chunk @ W^T`` and the CE statistics chunk by chunk, backward recomputes each
logits chunk, turns it into the CE grad in place and accumulates ``dh`` / ``dW``
(fp32). At seq 32768, TP1 this replaces a 16 GB logits tensor (plus its grad)
with one ~1 GB chunk, at the cost of one extra output-layer GEMM in backward.
"""

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

_BLOCK = 4096

if HAVE_TRITON:

    @triton.jit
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

    @triton.jit
    def _ce_bwd_kernel(
        logits_ptr,
        grad_in_ptr,
        target_ptr,
        max_ptr,
        sum_ptr,
        gout_ptr,
        stride,
        n_cols,
        vocab_start,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(logits_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        mx = tl.load(max_ptr + row)
        inv_sum = 1.0 / tl.load(sum_ptr + row)
        g = tl.load(gout_ptr + row).to(tl.float32)
        t = tl.load(target_ptr + row) - vocab_start
        p = tl.exp(x - mx) * inv_sum
        p = p - tl.where(cols == t, 1.0, 0.0)
        tl.store(
            grad_in_ptr + row * stride + cols, (p * g).to(grad_in_ptr.dtype.element_ty), mask=mask
        )


def _local_stats(logits_2d, target_1d, vocab_start):
    """Per-row local max, sum-exp and target logit (NaN if the target is on another rank)."""
    n, v = logits_2d.shape
    dev = logits_2d.device
    local_max = torch.empty(n, dtype=torch.float32, device=dev)
    local_sum = torch.empty(n, dtype=torch.float32, device=dev)
    pred = torch.empty(n, dtype=torch.float32, device=dev)
    if n:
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
    return local_max, local_sum, pred


def _reduce_stats(local_max, local_sum, pred, tp_group):
    """Global (max, sum_exp, loss) over the TP group, in the native CE's collective order."""
    global_max = local_max.clone()
    multi_rank = tp_group is not None and dist.get_world_size(tp_group) > 1
    if multi_rank:
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
    pred_sum = torch.stack(
        [
            torch.nan_to_num(pred - global_max, nan=0.0),
            local_sum * torch.exp(local_max - global_max),
        ]
    )
    if multi_rank:
        dist.all_reduce(pred_sum, op=dist.ReduceOp.SUM, group=tp_group)
    predicted_logits, sum_exp = pred_sum[0], pred_sum[1]
    return global_max, sum_exp, torch.log(sum_exp) - predicted_logits


def _ce_grad(logits_2d, grad_input, target_1d, global_max, sum_exp, grad_loss, vocab_start):
    """grad_input = (softmax - onehot) * grad_loss; grad_input may alias logits_2d."""
    n, v = logits_2d.shape
    if n:
        _ce_bwd_kernel[(n, triton.cdiv(v, _BLOCK))](
            logits_2d,
            grad_input,
            target_1d,
            global_max,
            sum_exp,
            grad_loss,
            logits_2d.stride(0),
            v,
            vocab_start,
            BLOCK=_BLOCK,
            num_warps=8,
        )


def _tp_rank(tp_group):
    return tp_group.rank() if tp_group is not None else 0


class _TritonVocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group):
        v = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.reshape(-1, v)
        if logits_2d.stride(-1) != 1:
            logits_2d = logits_2d.contiguous()
        target_1d = target.reshape(-1).contiguous()
        vocab_start = _tp_rank(tp_group) * v
        stats = _local_stats(logits_2d, target_1d, vocab_start)
        global_max, sum_exp, loss = _reduce_stats(*stats, tp_group)
        ctx.shape = vocab_parallel_logits.shape
        ctx.vocab_start = vocab_start
        ctx.save_for_backward(logits_2d, target_1d, global_max, sum_exp)
        return loss.view_as(target)

    @staticmethod
    def backward(ctx, grad_output):
        logits_2d, target_1d, global_max, sum_exp = ctx.saved_tensors
        grad_input = torch.empty_like(logits_2d)
        _ce_grad(
            logits_2d,
            grad_input,
            target_1d,
            global_max,
            sum_exp,
            grad_output.reshape(-1).contiguous(),
            ctx.vocab_start,
        )
        return grad_input.view(ctx.shape), None, None


def triton_vocab_parallel_cross_entropy(vocab_parallel_logits, target, tp_group):
    """Same contract as ``fused_vocab_parallel_cross_entropy``."""
    return _TritonVocabParallelCrossEntropy.apply(vocab_parallel_logits, target, tp_group)


class _FusedOutputCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, tp_group, rows):
        n, v = hidden.size(0), weight.size(0)
        vocab_start = _tp_rank(tp_group) * v
        dev = hidden.device
        gmax = torch.empty(n, dtype=torch.float32, device=dev)
        gsum = torch.empty(n, dtype=torch.float32, device=dev)
        loss = torch.empty(n, dtype=torch.float32, device=dev)
        for s in range(0, n, rows):
            e = min(n, s + rows)
            logits = hidden[s:e] @ weight.t()
            stats = _local_stats(logits, target[s:e], vocab_start)
            del logits
            gmax[s:e], gsum[s:e], loss[s:e] = _reduce_stats(*stats, tp_group)
        ctx.save_for_backward(hidden, weight, target, gmax, gsum)
        ctx.rows, ctx.vocab_start = rows, vocab_start
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, weight, target, gmax, gsum = ctx.saved_tensors
        n = hidden.size(0)
        grad_loss = grad_loss.contiguous()
        dh = torch.empty_like(hidden)
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        for s in range(0, n, ctx.rows):
            e = min(n, s + ctx.rows)
            logits = hidden[s:e] @ weight.t()
            _ce_grad(
                logits, logits, target[s:e], gmax[s:e], gsum[s:e], grad_loss[s:e], ctx.vocab_start
            )
            torch.matmul(logits, weight, out=dh[s:e])
            dw.add_(logits.t() @ hidden[s:e])
            del logits
        return dh, dw.to(weight.dtype), None, None, None


def fused_output_cross_entropy(
    hidden_states, output_layer, output_weight, labels, config, **unused_kwargs
):
    """``GPTModel._postprocess`` output processor: LM-head GEMM + CE loss in row chunks.

    Returns the per-token loss as ``[b, s]``, like ``compute_language_model_loss``.
    """
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    weight = output_weight if output_weight is not None else output_layer.weight
    tp_group = getattr(output_layer, "tp_group", None)
    if getattr(output_layer, "sequence_parallel", False):
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=True, group=tp_group
        )
    s, b, h = hidden_states.shape
    # [b, s] labels -> [s, b] flattened like the hidden rows.
    target = labels.transpose(0, 1).reshape(-1).contiguous()
    loss = _FusedOutputCrossEntropy.apply(
        hidden_states.reshape(s * b, h),
        weight,
        target,
        tp_group,
        config.fused_output_cross_entropy_chunk_size,
    )
    return loss.view(s, b).transpose(0, 1).contiguous()
