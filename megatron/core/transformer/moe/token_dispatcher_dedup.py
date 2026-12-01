# Copyright (c) BAAI Corporation.
"""Rank-deduplicated alltoall MoE token dispatcher (``TransformerConfig.moe_alltoall_dedup``).

``MoEAlltoAllTokenDispatcher`` sends one copy of a token per selected expert (topk
copies). When several of a token's experts live on the same EP rank, the same hidden
vector crosses the link several times. With 256 experts on 8 ranks and top-8 routing a
token reaches ~5.3 distinct ranks, so ~1/3 of the dispatch and combine bytes are
duplicates.

This dispatcher sends each token once per destination rank, together with its
[num_local_experts] routing mask and probs (bytes per row: 2*H for the hidden vs
5*num_local_experts for the metadata). The destination expands the received rows to
per-expert rows in the same order as permute + sort_chunks_by_idxs, so experts get the
same inputs. Combine sums each token's expert outputs on the expert rank before the
return alltoall, and the source rank sums the per-rank partial outputs. Results differ
from the regular dispatcher only by bf16 summation order.
"""

import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.plugin.decorators import overridable
from megatron.plugin.platform import get_platform


@overridable
def expand_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Return ``x[idx]``; rows may repeat, and autograd sums the repeated rows."""
    return x.index_select(0, idx)


@overridable
def sum_rows(x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
    """Return ``out`` with ``out[r] = sum(x[i] for i where idx[i] == r)``, ``n`` rows."""
    return torch.zeros(n, *x.shape[1:], dtype=x.dtype, device=x.device).index_add(0, idx, x)


def _true_positions(mask_2d: torch.Tensor, count: int) -> torch.Tensor:
    """Flat indices of the True entries of a 2D bool tensor in row-major order.

    ``count`` is the (host-side) number of True entries, so this needs no device sync.
    """
    flat = mask_2d.reshape(-1)
    order = torch.argsort(flat.to(torch.int8), descending=True, stable=True)
    return order[:count]


class MoEAlltoAllDedupTokenDispatcher(MoEAlltoAllTokenDispatcher):
    """``MoEAlltoAllTokenDispatcher`` that sends each token once per destination EP rank."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.config
        self.dedup = (
            self.tp_size == 1
            and self.ep_size > 1
            and not self.drop_and_pad
            and not cfg.moe_permute_fusion
            and cfg.moe_expert_capacity_factor is None
            and not getattr(cfg, "moe_router_padding_for_quantization", False)
            and not getattr(cfg, "moe_router_padding_for_fp8", False)
        )

    def dispatch_preprocess(self, hidden_states, routing_map, probs):
        """Select one row per (token, destination rank) and its local-expert mask and probs."""
        if not self.dedup:
            return super().dispatch_preprocess(hidden_states, routing_map, probs)
        self.hidden_shape = hidden_states.shape
        self.probs = probs
        self.routing_map = routing_map
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self.hidden_shape_before_permute = hidden_states.shape
        num_tokens = routing_map.size(0)
        num_ranks, num_local = self.ep_size, self.num_local_experts

        rmap3 = routing_map.view(num_tokens, num_ranks, num_local)
        rank_map = rmap3.any(dim=-1)  # [T, R]
        # One small allgather: per-expert counts (for tokens_per_expert) and
        # per-destination-rank row counts (for the alltoall splits).
        counts = torch.cat([routing_map.sum(dim=0), rank_map.sum(dim=0)]).long()
        gathered = torch.empty(num_ranks, counts.numel(), dtype=counts.dtype, device=counts.device)
        dist.all_gather_into_tensor(gathered, counts, group=self.ep_group)
        lo = self.local_expert_indices[0]
        tokens_per_expert = gathered[:, lo : lo + num_local].sum(dim=0)
        input_splits = counts[self.num_experts :]
        output_splits = gathered[:, self.num_experts + self.ep_rank]

        # Rank-major send order over the [R, T] (rank, token) grid, built without a
        # host sync; sliced once the counts are on the host.
        rank_map_rt = rank_map.T.contiguous()
        order = torch.argsort(rank_map_rt.reshape(-1).to(torch.int8), descending=True, stable=True)

        platform = get_platform()
        stream = self.cuda_dtoh_stream
        stream.wait_stream(platform.current_stream())
        with platform.stream(stream):
            host = torch.cat([tokens_per_expert, input_splits, output_splits]).to(
                "cpu", non_blocking=True
            )
        stream.record_event().synchronize()
        host = host.tolist()
        self.tokens_per_expert = torch.tensor(host[:num_local], dtype=torch.long)
        self.input_splits = host[num_local : num_local + num_ranks]
        self.output_splits = host[num_local + num_ranks :]

        sel = order[: sum(self.input_splits)]  # flat (rank, token) ids, rank-major
        token_idx = sel % num_tokens
        self._send_token_idx = token_idx
        send_tokens = expand_rows(hidden_states, token_idx)
        # Per sent row: its destination's local expert mask and probs. Rows of the
        # [T * R, L] view are (token, rank), so no transposed copy is needed.
        meta_rows = token_idx * num_ranks + sel // num_tokens
        meta_mask = rmap3.reshape(num_tokens * num_ranks, num_local).index_select(0, meta_rows)
        send_probs = probs.reshape(num_tokens * num_ranks, num_local).index_select(0, meta_rows)
        self._send_mask = meta_mask.to(torch.uint8)
        return send_tokens, send_probs

    def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
        """Alltoall the deduplicated rows, their probs and their local-expert masks."""
        if not self.dedup:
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
        recv_mask = torch.empty(
            sum(self.output_splits),
            self.num_local_experts,
            dtype=torch.uint8,
            device=self._send_mask.device,
        )
        dist.all_to_all_single(
            recv_mask, self._send_mask, self.output_splits, self.input_splits, group=self.ep_group
        )
        self._recv_mask = recv_mask
        self._send_mask = None
        return recv_tokens, recv_probs

    def dispatch_postprocess(self, global_input_tokens, global_probs):
        """Expand received rows to expert-major per-expert rows."""
        if not self.dedup:
            return super().dispatch_postprocess(global_input_tokens, global_probs)
        n_recv = global_input_tokens.size(0)
        n_expert_rows = int(self.tokens_per_expert.sum())
        # Expert-major and stable: per local expert, the received rows in order
        # (source rank, then source token order), as permute + sort_chunks_by_idxs.
        flat = _true_positions(self._recv_mask.T.contiguous().bool(), n_expert_rows)
        self._recv_row_idx = flat % n_recv
        self._n_recv = n_recv
        self._recv_mask = None
        expert_tokens = expand_rows(global_input_tokens, self._recv_row_idx)
        expert_probs = global_probs.T.contiguous().view(-1).index_select(0, flat)
        tokens_per_expert = self.tokens_per_expert
        self.tokens_per_expert = None
        return expert_tokens, tokens_per_expert, expert_probs

    def combine_preprocess(self, hidden_states):
        """Sum each received row's expert outputs."""
        if not self.dedup:
            return super().combine_preprocess(hidden_states)
        out = sum_rows(hidden_states, self._recv_row_idx, self._n_recv)
        self._recv_row_idx = None
        return out

    def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        """Return the per-rank partial outputs to the source ranks."""
        if not self.dedup:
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
        """Sum each token's per-rank partial outputs."""
        if not self.dedup:
            return super().combine_postprocess(permutated_local_input_tokens)
        output = sum_rows(
            permutated_local_input_tokens, self._send_token_idx, self.hidden_shape_before_permute[0]
        )
        self._send_token_idx = None
        output = output.view(self.hidden_shape)
        if self.shared_experts is not None:
            output += self.shared_experts.get_output()
        return output
