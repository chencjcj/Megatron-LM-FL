# Copyright (c) 2026, BAAI. All rights reserved.
"""Reuse the normalized AG only within the same BF16 LayerNormLinear autograd node."""
import contextvars
import functools
import importlib
import inspect

import torch

from megatron.core.tensor_parallel.random import is_checkpointing

te = importlib.import_module("transformer_engine.pytorch.module.layernorm_linear")
active = contextvars.ContextVar("tp_ln_ag_scope", default=None)
counts = [0, 0]


def install():
    cls = te._LayerNormLinear
    fwd, bwd, ag = cls.forward, cls.backward, te.gather_along_first_dim
    if getattr(fwd, "_single_ag", False):
        raise RuntimeError("Already installed")
    names = list(inspect.signature(fwd).parameters)[1:]
    required = [
        "weight",
        "is_grad_enabled",
        "parallel_mode",
        "activation_dtype",
        "tp_size",
        "sequence_parallel",
        "fp8",
        "cpu_offloading",
        "fsdp_group",
        "return_layernorm_output",
        "ub_overlap_ag_fprop",
        "ub_bulk_dgrad",
        "ub_bulk_wgrad",
    ]
    # TE-FL packs the non-tensor options into a single tuple. Read the
    # unpacking names once and reject a version without the expected fields.
    packed = []
    if "non_tensor_args" in names:
        import ast
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(fwd)))
        (target,) = [
            node.targets[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id == "non_tensor_args"
            and isinstance(node.targets[0], ast.Tuple)
        ]
        packed = [field.id for field in target.elts]
    if not all(k in names or k in packed for k in required):
        raise RuntimeError("TE version unsupported")

    @functools.wraps(fwd)
    def forward(ctx, *args, **kwargs):
        if ctx is None or not is_checkpointing():
            return fwd(ctx, *args, **kwargs)
        opts = dict(zip(names, args))
        opts.update(kwargs)
        if packed:
            opts.update(zip(packed, opts["non_tensor_args"], strict=True))
        if (
            not opts["is_grad_enabled"]
            or opts["parallel_mode"] != "column"
            or opts["tp_size"] != 4
            or not opts["sequence_parallel"]
            or opts["activation_dtype"] != torch.bfloat16
            or not opts["weight"].requires_grad
            or tuple(opts["weight"].shape) not in [(4352, 3072), (5152, 3072)]
            or any(
                opts[k]
                for k in (
                    "fp8",
                    "cpu_offloading",
                    "return_layernorm_output",
                    "ub_overlap_ag_fprop",
                    "ub_bulk_dgrad",
                    "ub_bulk_wgrad",
                )
            )
            or opts["fsdp_group"] is not None
        ):
            return fwd(ctx, *args, **kwargs)
        token = active.set(("capture", ctx))
        try:
            return fwd(ctx, *args, **kwargs)
        finally:
            active.reset(token)

    forward._single_ag = True

    @functools.wraps(bwd)
    def backward(ctx, *args, **kwargs):
        if not hasattr(ctx, "_tp_ag_saved"):
            return bwd(ctx, *args, **kwargs)
        token = active.set(("consume", ctx))
        try:
            result = bwd(ctx, *args, **kwargs)
            if hasattr(ctx, "_tp_ag_saved"):
                raise RuntimeError("Saved normalized activation not consumed")
            return result
        finally:
            active.reset(token)

    def gather(x, group, *args, **kwargs):
        scope = active.get()
        if scope is None:
            return ag(x, group, *args, **kwargs)
        phase, ctx = scope
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[-1] != 3072
            or kwargs.get("quantizer") is not None
            or group.size() != 4
        ):
            raise RuntimeError("Unexpected normalized activation")
        if phase == "capture":
            if hasattr(ctx, "_tp_ag_saved") or kwargs.get("async_op", False):
                raise RuntimeError("Unexpected gather call")
            total, work = ag(x, group, *args, **kwargs)
            if work is not None:
                raise RuntimeError("Unexpected unfinished gather")
            # TE-FL clears the returned object's .data after forward GEMM.
            # Keep a separate tensor handle with shared storage and version counter.
            ctx._tp_ag_saved = (
                total.detach(),
                group,
                x.data_ptr(),
                x.shape,
                x._version,
                total._version,
            )
            counts[0] += 1
            return total, work
        total, saved_group, ptr, shape, version, tver = ctx._tp_ag_saved
        del ctx._tp_ag_saved
        if (
            total.shape != (x.size(0) * group.size(), x.size(1))
            or group is not saved_group
            or x.data_ptr() != ptr
            or x.shape != shape
            or x._version != version
            or total._version != tver
        ):
            raise RuntimeError("Gather lifetime or version mismatch")
        counts[1] += 1
        return total, None

    cls.forward = staticmethod(forward)
    cls.backward = staticmethod(backward)
    te.gather_along_first_dim = gather

    def undo():
        cls.forward = staticmethod(fwd)
        cls.backward = staticmethod(bwd)
        te.gather_along_first_dim = ag

    return undo
