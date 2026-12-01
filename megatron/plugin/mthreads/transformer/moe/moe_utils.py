# Copyright (c) BAAI Corporation.
"""MUSA overrides for unfused MoE token permutation (muDNN bool sort, split/cat and scatter costs)."""

import numpy as np
import torch

from megatron.core.transformer.moe import moe_utils


def permute(
    tokens: torch.Tensor,
    routing_map: torch.Tensor,
    probs: torch.Tensor | None = None,
    num_out_tokens: int | None = None,
    fused: bool = False,
    drop_and_pad: bool = False,
    tokens_per_expert: torch.Tensor | None = None,
    align_size: int = 0,
) -> tuple[
    torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    """Use integer routing keys because bool stable argsort fails on MUSA.

    In the validated MUSA runtime, the core bool argsort raises
    ``SortCall MUDNN failed`` before expert computation. Its int8 path works,
    and False/True become 0/1 without changing the order or equality of keys.
    Stable sorting must still preserve token order within each expert.
    """
    # Fused kernels bypass this bool sort; capacity padding already uses int8.
    # Keep those paths and other devices on the core implementation. Calling
    # __wrapped__ avoids dispatching back into this override recursively.
    if fused or drop_and_pad or tokens.device.type != "musa":
        return moe_utils.permute.__wrapped__(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            fused=fused,
            drop_and_pad=drop_and_pad,
            tokens_per_expert=tokens_per_expert,
            align_size=align_size,
        )

    assert num_out_tokens is not None, "num_out_tokens is required for the argsort-based permute"
    # Normalize truth values before casting: directly casting a non-bool mask
    # to int8 could truncate nonzero values and change which routes are selected.
    routing_keys = routing_map.bool().to(torch.int8).T.contiguous()
    # Keep argsort and a fixed output length for graph capture; masked_select
    # would make the output shape depend on device-side routing values.
    flat_sorted = routing_keys.reshape(-1).argsort(descending=True, stable=True)[:num_out_tokens]
    sorted_indices = flat_sorted % tokens.shape[0]
    permuted_probs = None
    if probs is not None:
        permuted_probs = probs.T.contiguous().reshape(-1)[flat_sorted]
    permuted_input = tokens.index_select(0, sorted_indices)
    return permuted_input, permuted_probs, sorted_indices, None, tokens_per_expert


def _row_permutation(split_sizes, sorted_idxs):
    """Row gather order (and its inverse) that reorders the chunks of ``split_sizes``."""
    sizes = np.asarray(split_sizes.tolist(), dtype=np.int64)
    order = np.asarray(sorted_idxs.tolist(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    out_sizes = sizes[order]
    total = int(out_sizes.sum())
    # Row r of the output belongs to chunk order[k]; its source row is
    # starts[order[k]] + (r - out_starts[k]).
    out_starts = np.concatenate(([0], np.cumsum(out_sizes)[:-1]))
    perm = np.repeat(starts[order] - out_starts, out_sizes) + np.arange(total, dtype=np.int64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(total, dtype=np.int64)
    return perm, inv


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, grad):
        (inv,) = ctx.saved_tensors
        return grad.index_select(0, inv), None, None


def sort_chunks_by_idxs(input, split_sizes, sorted_idxs, probs=None, fused=False):
    """Reorder chunks with one row gather instead of split + cat.

    The unfused core version splits the tokens into ep_size * num_local_experts
    chunks and concatenates them in a new order. On MUSA one torch.cat over a few
    hundred chunks becomes dozens of small concat kernels (forward and again in
    SplitWithSizesBackward), about 30% of all kernel launches per step for
    Qwen3.6-35B-A3B; the TE fused kernel is slower on MT-TE. The row permutation
    is built on the host from the (already host-side) split sizes. Both directions
    are pure row copies, so outputs and gradients are bit-identical.
    """
    if fused or input.device.type != "musa":
        return moe_utils.sort_chunks_by_idxs.__wrapped__(
            input, split_sizes, sorted_idxs, probs=probs, fused=fused
        )
    perm, inv = _row_permutation(split_sizes, sorted_idxs)
    perm = torch.from_numpy(perm).pin_memory().to(input.device, non_blocking=True)
    inv = torch.from_numpy(inv).pin_memory().to(input.device, non_blocking=True)
    output = _GatherRows.apply(input, perm, inv)
    permuted_probs = _GatherRows.apply(probs, perm, inv) if probs is not None else None
    return output, permuted_probs


class _GatherSumUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, sorted_indices, num_tokens):
        topk = tokens.size(0) // num_tokens
        order = torch.argsort(sorted_indices, stable=True)
        grouped = tokens.index_select(0, order).view(num_tokens, topk, tokens.size(1))
        ctx.save_for_backward(sorted_indices)
        return grouped.sum(dim=1, dtype=torch.float32).to(tokens.dtype)

    @staticmethod
    def backward(ctx, grad):
        (sorted_indices,) = ctx.saved_tensors
        return grad.index_select(0, sorted_indices), None, None


def unpermute(
    permuted_tokens,
    sorted_indices,
    restore_shape,
    probs=None,
    routing_map=None,
    fused=False,
    drop_and_pad=False,
    **kwargs,
):
    """Combine with a row gather + fp32 sum instead of scatter_add.

    The unfused core version materializes an expanded int64 index
    ([T*topk, hidden], ~1 GB for 8192 tokens x top8 x 2048) and runs a slow bf16
    scatter on MUSA (~0.46 s per step for Qwen3.6-35B-A3B). Without token dropping
    every token appears exactly topk times in sorted_indices, so the combine is a
    gather into [T, topk, H] (stable argsort groups each token's copies) and a sum
    over topk in fp32, rounded once. The backward is one index_select.
    """
    num_tokens = restore_shape[0]
    if (
        fused
        or drop_and_pad
        or probs is not None
        or any(v is not None for v in kwargs.values())
        or permuted_tokens.device.type != "musa"
        or num_tokens == 0
        or permuted_tokens.size(0) % num_tokens != 0
        or permuted_tokens.size(0) != sorted_indices.numel()
    ):
        return moe_utils.unpermute.__wrapped__(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs=probs,
            routing_map=routing_map,
            fused=fused,
            drop_and_pad=drop_and_pad,
            **kwargs,
        )
    return _GatherSumUnpermute.apply(permuted_tokens, sorted_indices, num_tokens)
