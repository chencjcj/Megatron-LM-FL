# Copyright (c) 2026, BAAI. All rights reserved.
"""Fixed EP placement primitives. No training setup, retries or checkpoint writes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Placement:
    # Comms and physical weight tensors use slots. Router and auxiliary loss use logical IDs.
    logical_at_slot: tuple
    slot_of_logical: tuple

    def __post_init__(self):
        if len(self.logical_at_slot) != 256 or len(self.slot_of_logical) != 256:
            raise ValueError("expected 256 experts")
        if any(type(i) is not int for i in self.logical_at_slot + self.slot_of_logical):
            raise TypeError("expected integer indices")
        if sorted(self.logical_at_slot) != list(range(256)) or any(
            self.slot_of_logical[e] != i for i, e in enumerate(self.logical_at_slot)
        ):
            raise ValueError("not an invertible expert placement")

    @classmethod
    def parse(cls, row: list[int]) -> "Placement":
        """Derive the inverse from a single slot-to-logical permutation."""
        if (
            len(row) != 256
            or any(type(i) is not int for i in row)
            or sorted(row) != list(range(256))
        ):
            raise ValueError("Expected a permutation of 256 logical experts")
        inverse = [0] * len(row)
        for slot, expert in enumerate(row):
            inverse[expert] = slot
        return cls(tuple(row), tuple(inverse))

    def inverse(self):
        return Placement(self.slot_of_logical, self.logical_at_slot)

    def route(self, mask, probs, index):
        # Never recompute top-k or infer the mask from nonzero probabilities.
        if (
            mask.ndim != 2
            or mask.shape != probs.shape
            or mask.shape[1] != 256
            or index.shape != (256,)
        ):
            raise ValueError("route shape mismatch")
        return mask.index_select(1, index), probs.index_select(1, index)

    def exchange_plan(self, rank):
        # Sender packs destination-major, then in that destination's slot order.
        if not 0 <= rank < 8:
            raise ValueError("bad EP rank")
        own = [e % 32 for e in self.logical_at_slot if e // 32 == rank]
        sends = [
            sum(e // 32 == rank for e in self.logical_at_slot[d * 32 : (d + 1) * 32])
            for d in range(8)
        ]
        needed = self.logical_at_slot[rank * 32 : rank * 32 + 32]
        recv = [sum(e // 32 == s for e in needed) for s in range(8)]
        # Each source sent its subset in destination-slot order.
        received = sorted(range(32), key=lambda j: needed[j] // 32)
        reorder = [received.index(j) for j in range(32)]
        if sorted(own) != list(range(32)) or sum(sends) != 32 or sum(recv) != 32:
            raise ValueError("incomplete exchange")
        return own, sends, recv, reorder

    def exchange(self, local, group):
        import torch
        import torch.distributed as dist

        if group.size() != 8 or local.shape[0] != 32 or local.requires_grad:
            raise ValueError(
                "expected 32 detached equal-sized weight or gradient shards per EP8 rank"
            )
        own, sends, recv, reorder = self.exchange_plan(group.rank())
        indices = lambda v: torch.tensor(v, dtype=torch.long, device=local.device)
        packed = local.index_select(0, indices(own)).contiguous()
        result = torch.empty_like(packed)
        dist.all_to_all_single(
            result, packed, output_split_sizes=recv, input_split_sizes=sends, group=group
        )
        return result.index_select(0, indices(reorder))
