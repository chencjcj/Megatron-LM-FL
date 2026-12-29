# Copyright (c) 2026, BAAI. All rights reserved.
"""VJP of the bias-free expert projection and rank-deduplicated combine.
No replacement of real forward outputs: this is called only inside the
checkpoint's backward, after a fresh replay of routing, dispatch and FC1.
"""
import torch
import torch.distributed as dist

from ..transformer.moe.select_rows import select_rows


def inverse_combine(dy, send_ids, recv_ids, send_splits, recv_splits, group):
    rows = select_rows(dy.reshape(-1, dy.shape[-1]), send_ids)
    remote = rows.new_empty((sum(recv_splits), rows.shape[1]))
    dist.all_to_all_single(
        remote,
        rows,
        output_split_sizes=list(recv_splits),
        input_split_sizes=list(send_splits),
        group=group,
    )
    del rows
    return select_rows(remote, recv_ids)


def tail_vjp(dy, z, weights, splits, dispatcher):
    from transformer_engine.pytorch.module.grouped_linear import _2X_ACC_DGRAD, _2X_ACC_WGRAD

    from .te_gemm import general_grouped_gemm

    if len(weights) != len(splits) or sum(splits) != len(z) or z.dtype != torch.bfloat16:
        raise ValueError("unexpected expert matrix or token count")
    if not all(
        p.requires_grad
        and p.dtype == z.dtype
        and p.main_grad.dtype == torch.float32
        and p.shape == (dy.shape[-1], z.shape[-1])
        for p in weights
    ):
        raise ValueError("expected BF16 FC2 parameters and FP32 accumulation")
    if (
        dispatcher.shared_experts is not None
        or not dispatcher._dedup
        or not dispatcher._use_gather_sum
    ):
        raise ValueError("not a plain deduplicated expert dispatcher")
    grad = inverse_combine(
        dy,
        dispatcher._send_token_idx,
        dispatcher._recv_row_idx,
        dispatcher.input_splits,
        dispatcher.output_splits,
        dispatcher.ep_group,
    )
    dispatcher._send_token_idx = None
    dispatcher._recv_row_idx = None
    if grad.shape != (len(z), dy.shape[-1]):
        raise ValueError("reverse combine mismatch")
    part = list(grad.split(splits, dim=0))
    dz = torch.empty_like(z, memory_format=torch.contiguous_format)
    with torch.no_grad():
        general_grouped_gemm(
            weights,
            part,
            list(dz.split(splits, dim=0)),
            z.dtype,
            layout="NN",
            m_splits=splits,
            grad=True,
            use_split_accumulator=_2X_ACC_DGRAD,
        )
        general_grouped_gemm(
            list(z.detach().split(splits, dim=0)),
            part,
            [p.main_grad for p in weights],
            z.dtype,
            layout="NT",
            m_splits=splits,
            grad=True,
            use_bias=False,
            use_split_accumulator=_2X_ACC_WGRAD,
            accumulate=True,
        )
    return dz
