# Copyright (c) 2026, BAAI. All rights reserved.
"""Rank-deduplicated MoE all-to-all token dispatcher override for MUSA.

Enabled via ``FLAGSCALE_MUSA_MOE_DEDUP_A2A=1`` with optional Triton CSR
gather+sum via ``FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM=1``. Sends each token once
per destination EP rank with its local-expert mask and probs instead of once
per selected expert. Falls back to the core ``MoEAlltoAllTokenDispatcher``
behavior whenever the flag is unset or unsupported modes are active.
"""

import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.plugin.mthreads._env import env_flag
from megatron.plugin.platform import get_platform

from .select_rows import select_rows

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _gather_sum_kernel(x, order, offs, out, H, BH: tl.constexpr):
        r = tl.program_id(0)
        cols = tl.program_id(1) * BH + tl.arange(0, BH)
        m = cols < H
        s = tl.load(offs + r)
        e = tl.load(offs + r + 1)
        acc = tl.zeros([BH], dtype=tl.float32)
        for i in range(s, e):
            j = tl.load(order + i).to(tl.int64)
            acc += tl.load(x + j * H + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(out + r.to(tl.int64) * H + cols, acc.to(out.dtype.element_ty), mask=m)

except Exception:
    _triton = None


def _csr(idx: torch.Tensor, n: int):
    """Return ``(order, offsets)`` grouping rows of ``idx`` by value, cached on ``idx``."""
    c = getattr(idx, "_fs_csr", None)
    if c is None or c[0] != n:
        order = torch.argsort(idx, stable=True)
        offs = torch.zeros(n + 1, dtype=torch.long, device=idx.device)
        torch.cumsum(torch.bincount(idx, minlength=n), 0, out=offs[1:])
        c = (n, order, offs)
        idx._fs_csr = c
    return c[1], c[2]


def _gather_sum(x: torch.Tensor, idx: torch.Tensor | None, n: int, csr=None) -> torch.Tensor:
    order, offs = csr if csr is not None else _csr(idx, n)
    x = x.contiguous()
    h = x.shape[1:].numel()
    out = torch.empty(n, *x.shape[1:], dtype=x.dtype, device=x.device)
    if n:
        bh = 1024
        _gather_sum_kernel[(n, (h + bh - 1) // bh)](x, order, offs, out, h, BH=bh, num_warps=4)
    return out


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        ctx.n = x.size(0)
        ctx.csr = _csr(idx, ctx.n)
        return select_rows(x, idx)

    @staticmethod
    def backward(ctx, grad):
        return _gather_sum(grad, None, ctx.n, ctx.csr), None


class _SumRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, n):
        ctx.save_for_backward(idx)
        return _gather_sum(x, idx, n)

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        return grad.index_select(0, idx), None, None


def _true_positions(mask_2d: torch.Tensor, count: int) -> torch.Tensor:
    """Flat indices of True entries of a 2D bool tensor in row-major order, without a sync."""
    flat = mask_2d.reshape(-1)
    order = torch.argsort(flat.to(torch.int8), descending=True, stable=True)
    return order[:count]


class MoEAlltoAllDedupTokenDispatcher(MoEAlltoAllTokenDispatcher):
    """MUSA override for ``MoEAlltoAllTokenDispatcher`` with opt-in rank deduplication."""

    # An optional per-instance stable compactor replaces only the index mapping,
    # never the shared expert lifecycle, transport, or stream synchronization.
    route_compactor = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.config
        self._dedup = (
            env_flag("FLAGSCALE_MUSA_MOE_DEDUP_A2A", False)
            and self.tp_size == 1
            and self.ep_size > 1
            and not self.drop_and_pad
            and not cfg.moe_permute_fusion
            and cfg.moe_expert_capacity_factor is None
            and not getattr(cfg, "moe_router_padding_for_quantization", False)
            and not getattr(cfg, "moe_router_padding_for_fp8", False)
        )
        self._use_gather_sum = (
            env_flag("FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM", False) and _triton is not None
        )
        self._platform = get_platform()

    def _expand_rows(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if self._use_gather_sum:
            return _ExpandRows.apply(x, idx)
        return x.index_select(0, idx)

    def _sum_rows(self, x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
        if self._use_gather_sum:
            return _SumRows.apply(x, idx, n)
        return torch.zeros(n, *x.shape[1:], dtype=x.dtype, device=x.device).index_add(0, idx, x)

    def dispatch_preprocess(self, hidden_states, routing_map, probs):
        if not self._dedup:
            return super().dispatch_preprocess(hidden_states, routing_map, probs)
        self.hidden_shape = hidden_states.shape
        self.probs = probs
        self.routing_map = routing_map
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        # Shared experts consume the original, unpermuted input, just as in the
        # core dispatcher. FC1 below relies on the cache populated by this call.
        if self.shared_experts is not None:
            self.shared_experts.pre_forward_comm(hidden_states.view(self.hidden_shape))
        self.hidden_shape_before_permute = hidden_states.shape
        num_tokens = routing_map.size(0)
        ep_size, local_experts = self.ep_size, self.num_local_experts

        rmap3 = routing_map.view(num_tokens, ep_size, local_experts)
        rank_map = rmap3.any(dim=-1)  # [T, R]
        counts = torch.cat([routing_map.sum(dim=0), rank_map.sum(dim=0)]).long()
        gathered = torch.empty(ep_size, counts.numel(), dtype=counts.dtype, device=counts.device)
        dist.all_gather_into_tensor(gathered, counts, group=self.ep_group)
        lo = self.local_expert_indices[0]
        tokens_per_expert = gathered[:, lo : lo + local_experts].sum(dim=0)
        input_splits = counts[self.num_experts :]
        output_splits = gathered[:, self.num_experts + self.ep_rank]

        compactor = self.route_compactor
        if compactor is None:
            order = torch.argsort(rank_map.T.flatten().to(torch.int8), descending=True, stable=True)
        else:
            prepared = compactor.prepare(rank_map)

        stream = self.cuda_dtoh_stream
        stream.wait_stream(self._platform.current_stream())
        with self._platform.stream(stream):
            host = torch.cat([tokens_per_expert, input_splits, output_splits]).to(
                "cpu", non_blocking=True
            )
        event = stream.record_event()
        event.synchronize()
        host = host.tolist()
        self.tokens_per_expert = torch.tensor(host[:local_experts], dtype=torch.long)
        self.input_splits = host[local_experts : local_experts + ep_size]
        self.output_splits = host[local_experts + ep_size :]
        n_send = sum(self.input_splits)

        if compactor is None:
            sel = order[:n_send]
            token_idx = sel % num_tokens
        else:
            sel, token_idx = compactor.finish(prepared, n_send)
        self._send_token_idx = token_idx
        send_tokens = self._expand_rows(hidden_states, token_idx)
        meta_rows = token_idx * ep_size + sel // num_tokens
        meta_mask = rmap3.reshape(num_tokens * ep_size, local_experts).index_select(0, meta_rows)
        send_probs = probs.reshape(num_tokens * ep_size, local_experts).index_select(0, meta_rows)
        self._send_mask = meta_mask.to(torch.uint8)
        if compactor is not None:
            # Compacted dispatch retains indices, not full dense routing tensors.
            self.probs = self.routing_map = None
        return send_tokens, send_probs

    def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
        if not self._dedup:
            return super().token_dispatch(permutated_local_input_tokens, permuted_probs)
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        recv_tokens = all_to_all(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
        if self.shared_experts is not None:
            self.shared_experts.linear_fc1_forward_and_act(recv_tokens)
        recv_probs = all_to_all(
            self.ep_group,
            permuted_probs,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
        n_recv = sum(self.output_splits)
        recv_mask = torch.empty(
            n_recv, self.num_local_experts, dtype=torch.uint8, device=self._send_mask.device
        )
        dist.all_to_all_single(
            recv_mask, self._send_mask, self.output_splits, self.input_splits, group=self.ep_group
        )
        self._recv_mask = recv_mask
        self._send_mask = None
        return recv_tokens, recv_probs

    def dispatch_postprocess(self, global_input_tokens, global_probs):
        if not self._dedup:
            return super().dispatch_postprocess(global_input_tokens, global_probs)
        n_recv = global_input_tokens.size(0)
        n_exp = int(self.tokens_per_expert.sum())
        if self.route_compactor is None:
            flat = _true_positions(self._recv_mask.T.contiguous().bool(), n_exp)
            self._recv_row_idx = flat % n_recv
        else:
            flat, self._recv_row_idx = self.route_compactor.compact(self._recv_mask, n_exp)
        self._n_recv = n_recv
        self._recv_mask = None
        expert_tokens = self._expand_rows(global_input_tokens, self._recv_row_idx)
        expert_probs = global_probs.T.contiguous().view(-1).index_select(0, flat)
        tokens_per_expert = self.tokens_per_expert
        self.tokens_per_expert = None
        return expert_tokens, tokens_per_expert, expert_probs

    def combine_preprocess(self, hidden_states):
        if not self._dedup:
            return super().combine_preprocess(hidden_states)
        out = self._sum_rows(hidden_states, self._recv_row_idx, self._n_recv)
        self._recv_row_idx = None
        return out

    def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        if not self._dedup:
            return super().token_combine(hidden_states, async_finish, allocate_on_comm_stream)
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        out = all_to_all(
            self.ep_group,
            hidden_states,
            self.input_splits,
            self.output_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
        if self.shared_experts is not None:
            self.shared_experts.linear_fc2_forward(out)
            self.shared_experts.post_forward_comm()
        return out

    def combine_postprocess(self, permutated_local_input_tokens):
        if not self._dedup:
            return super().combine_postprocess(permutated_local_input_tokens)
        output = self._sum_rows(
            permutated_local_input_tokens, self._send_token_idx, self.hidden_shape_before_permute[0]
        )
        self._send_token_idx = None
        output = output.view(self.hidden_shape)
        if self.shared_experts is not None:
            output += self.shared_experts.get_output()
        return output
