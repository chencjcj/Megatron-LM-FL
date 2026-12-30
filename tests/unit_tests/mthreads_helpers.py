# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU-backed test doubles for MUSA tensor and dispatch tests."""

from types import SimpleNamespace

import torch


class _FakeMusaTensor:
    """CPU-backed tensor stand-in that reports a MUSA device for CPU-only CI."""

    def __init__(self, data):
        self.data = data
        self.device = SimpleNamespace(type="musa")
        self.shape = data.shape

    def size(self, dim=None):
        return self.data.size() if dim is None else self.data.size(dim)

    def index_select(self, dim, index):
        return self.data.index_select(dim, index)

    def new_zeros(self, shape):
        return _FakeMusaTensor(torch.zeros(shape, dtype=self.data.dtype))

    def new_empty(self, shape):
        return _FakeMusaTensor(torch.empty(shape, dtype=self.data.dtype))

    def copy_(self, other):
        self.data.copy_(other.data if isinstance(other, _FakeMusaTensor) else other)
        return self

    def __getitem__(self, item):
        return _FakeMusaTensor(self.data[item])
