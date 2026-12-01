# Copyright (c) BAAI Corporation.
"""MUSA Transformer-Engine module fixes: checkpoint extra state and GroupedLinear import."""

import torch


def apply_musa_te_extra_state_patch():
    """Skip empty ``_extra_state`` tensors when loading TE modules.

    The Qwen3.5 converter writes empty (``numel() == 0``) ``_extra_state`` byte
    tensors. TE's ops-based ``set_extra_state`` ignores those, but the MUSA TE
    build's ``TransformerEngineBaseModule.set_extra_state`` unpickles them and
    fails with ``EOFError: Ran out of input``. Add the same empty-tensor guard.
    """
    from transformer_engine.pytorch.module.base import TransformerEngineBaseModule

    orig = TransformerEngineBaseModule.set_extra_state
    if getattr(orig, "_mg_fl_musa_patched", False):
        return

    def set_extra_state(self, state):
        if isinstance(state, torch.Tensor) and state.numel() == 0:
            return
        return orig(self, state)

    set_extra_state._mg_fl_musa_patched = True
    TransformerEngineBaseModule.set_extra_state = set_extra_state
    print("[Megatron-LM-FL][MUSA] Patched TE set_extra_state to skip empty extra states.")


def apply_musa_te_grouped_linear_patch():
    """Provide ``musa_patch.mem_utils.MemMonitor`` for MUSA TE's GroupedLinear.

    The MUSA TE build's ``_GroupedLinear.forward`` unconditionally does
    ``from musa_patch.mem_utils import MemMonitor`` and bumps
    ``MemMonitor.max_token_num``, so every MoE layer fails with
    ``ModuleNotFoundError`` unless Moore Threads' megatron-lm-musa-patch is on
    the path. Importing that package runs its Megatron monkey patches (written
    for a different Megatron fork), so register a stub with just the counter
    instead when the real package is not importable.
    """
    import importlib.util
    import sys
    import types

    if "musa_patch" in sys.modules or importlib.util.find_spec("musa_patch") is not None:
        return

    class MemMonitor:
        max_token_num = 0

    pkg = types.ModuleType("musa_patch")
    pkg.__path__ = []
    mem_utils = types.ModuleType("musa_patch.mem_utils")
    mem_utils.MemMonitor = MemMonitor
    pkg.mem_utils = mem_utils
    sys.modules["musa_patch"] = pkg
    sys.modules["musa_patch.mem_utils"] = mem_utils
    print(
        "[Megatron-LM-FL][MUSA] Registered stub musa_patch.mem_utils.MemMonitor "
        "for TE GroupedLinear."
    )
