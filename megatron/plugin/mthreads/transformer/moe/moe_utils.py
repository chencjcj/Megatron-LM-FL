# Copyright (c) 2026, BAAI. All rights reserved.
"""MUSA overrides for MoE token permutation, chunk sorting, and unpermutation."""

import numpy as np
import torch

from megatron.core.transformer.moe import moe_utils
from megatron.plugin.mthreads._env import env_flag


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


# ---------------------------------------------------------------------------
# Gather-based sort_chunks_by_idxs (bit-identical)
# ---------------------------------------------------------------------------


def _row_permutation(split_sizes: torch.Tensor, sorted_idxs: torch.Tensor):
    sizes = np.asarray(split_sizes.tolist(), dtype=np.int64)
    order = np.asarray(sorted_idxs.tolist(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    out_sizes = sizes[order]
    total = int(out_sizes.sum())
    out_starts = np.concatenate(([0], np.cumsum(out_sizes)[:-1]))
    perm = np.repeat(starts[order] - out_starts, out_sizes) + np.arange(total, dtype=np.int64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(total, dtype=np.int64)
    return perm, inv


def _to_device(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).pin_memory().to(device, non_blocking=True)


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, grad):
        (inv,) = ctx.saved_tensors
        return grad.index_select(0, inv), None, None


def sort_chunks_by_idxs(
    input: torch.Tensor,
    split_sizes: torch.Tensor,
    sorted_idxs: torch.Tensor,
    probs: torch.Tensor | None = None,
    fused: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Replace split + cat over every (EP rank, local expert) chunk with one index_select."""
    if fused or input.device.type != "musa":
        return moe_utils.sort_chunks_by_idxs.__wrapped__(
            input, split_sizes, sorted_idxs, probs=probs, fused=fused
        )
    perm, inv = _row_permutation(split_sizes, sorted_idxs)
    perm = _to_device(perm, input.device)
    inv = _to_device(inv, input.device)
    output = _GatherRows.apply(input, perm, inv)
    permuted_probs = _GatherRows.apply(probs, perm, inv) if probs is not None else None
    return output, permuted_probs


# ---------------------------------------------------------------------------
# Opt-in gather + fp32-sum unpermute (FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE=1)
# ---------------------------------------------------------------------------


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


def _has_uniform_topk(sorted_indices: torch.Tensor, num_tokens: int) -> bool:
    """Return True only when every token appears the exact same number of times."""
    if num_tokens <= 0 or sorted_indices.numel() % num_tokens:
        return False
    topk = sorted_indices.numel() // num_tokens
    # Routing metadata may describe the original (unfiltered) assignments.
    # Grouping rows by a fixed top-k must be justified by the actual indices.
    counts = torch.bincount(sorted_indices, minlength=num_tokens)
    return counts.numel() == num_tokens and bool((counts == topk).all().item())


def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    restore_shape: torch.Size,
    probs: torch.Tensor | None = None,
    routing_map: torch.Tensor | None = None,
    fused: bool = False,
    drop_and_pad: bool = False,
    pad_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace scatter_add_ with gather + fp32 sum when FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE=1."""
    num_tokens = restore_shape[0]
    if (
        not env_flag("FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE", False)
        or fused
        or drop_and_pad
        or probs is not None
        or pad_offsets is not None
        or permuted_tokens.device.type != "musa"
        or num_tokens == 0
        or permuted_tokens.size(0) % num_tokens != 0
        or permuted_tokens.size(0) != sorted_indices.numel()
        or not _has_uniform_topk(sorted_indices, num_tokens)
    ):
        return moe_utils.unpermute.__wrapped__(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs=probs,
            routing_map=routing_map,
            fused=fused,
            drop_and_pad=drop_and_pad,
            pad_offsets=pad_offsets,
        )
    return _GatherSumUnpermute.apply(permuted_tokens, sorted_indices, num_tokens)
