# Copyright (c) 2026, BAAI. All rights reserved.
"""MUSA TransformerEngine compatibility fixes and userbuffer helpers.

Correctness / compatibility patches for Moore Threads TransformerEngine (MT-TE):
- ``apply_musa_te_layernorm_patch``: native-torch replacement for stubbed
  ``layernorm_fwd`` / ``layernorm_bwd`` bindings (used by DSA indexer k_norm
  and ViT LayerNormLinear/LayerNormMLP).
- ``apply_musa_te_rmsnorm_zero_centered_patch``: honor ``zero_centered_gamma``
  in MUSA TE RMSNorm kernels.
- ``apply_musa_te_extra_state_patch``: ignore empty ``_extra_state`` tensors
  during checkpoint loading.
- ``apply_musa_te_grouped_linear_patch``: register a minimal
  ``musa_patch.mem_utils.MemMonitor`` stub for MT-TE GroupedLinear.
- ``apply_musa_te_fix_empty_bias_patch``: convert 0-element ``bias`` tensors to
  ``None`` before ``general_gemm`` to avoid launching a wasted bias-grad kernel.
- ``apply_musa_ub_saved_ln_out_fix``: clone saved tensors / backward grads that
  alias shared userbuffer memory under ``tp_comm_overlap``.
- ``apply_musa_ub_skip_patch`` (opt-in via ``MG_FL_MUSA_UB_SKIP``): skip
  building unused userbuffer communicators.
"""

import importlib.util
import logging
import sys
import types

import torch

from megatron.plugin.mthreads._env import is_rank_0, option

logger = logging.getLogger(__name__)

_LN_PATCHED = False
_BIAS_PATCHED = False
_UB_SKIP_PATCHED = False
_UB_SAVED_LN_OUT_FIXED = False

# initialize_ub forwards the cfg's num_sm as the constructor's num_comm_sm; this
# sentinel marks a communicator to skip.
_SKIP_SENTINEL = -0x5B1


# ---------------------------------------------------------------------------
# LayerNorm & RMSNorm
# ---------------------------------------------------------------------------


def _native_layernorm_fwd(
    x,
    weight,
    bias,
    eps,
    ln_out,
    quantizer,
    out_dtype,
    sm_margin,  # noqa: ARG001 - unused, kept for signature parity
    zero_centered_gamma,
):
    """Native-torch replacement for TE's ``layernorm_fwd``."""
    # FP8: MT-TE LayerNormLinear/LayerNormMLP pass a high-precision ``ln_out``
    # buffer and cast to FP8 themselves when the returned tensor is not a
    # QuantizedTensor, so return the bf16 result and leave quantization to TE.
    # A pre-allocated quantized ``ln_out`` (userbuffers path) is quantized here.
    quantized_out = None
    if quantizer is not None and ln_out is not None and type(ln_out) is not torch.Tensor:
        quantized_out, ln_out = ln_out, None

    inp_dtype = x.dtype
    x_fp32 = x.float()

    means = x_fp32.mean(dim=-1)
    var = x_fp32.var(dim=-1, unbiased=False)
    rstdevs = torch.rsqrt(var + eps)
    x_hat = (x_fp32 - means.unsqueeze(-1)) * rstdevs.unsqueeze(-1)

    w = weight.float()
    if zero_centered_gamma:
        w = 1.0 + w
    y = (x_hat * w.unsqueeze(0) + bias.float().unsqueeze(0)).to(inp_dtype)

    if quantized_out is not None:
        y = quantizer.quantize(y, out=quantized_out)
    elif ln_out is not None:
        ln_out.copy_(y)
        y = ln_out

    return y, means, rstdevs


def _native_layernorm_bwd(
    dy,
    x,
    means,
    rstdevs,
    weight,
    sm_margin,  # noqa: ARG001 - unused, kept for signature parity
    zero_centered_gamma,
):
    """Native-torch replacement for TE's ``layernorm_bwd``."""
    inp_dtype = x.dtype
    x_fp32 = x.float()
    dy_fp32 = dy.float()

    means = means.unsqueeze(-1)
    rstdevs = rstdevs.unsqueeze(-1)
    x_hat = (x_fp32 - means) * rstdevs

    w = weight.float()
    if zero_centered_gamma:
        w = 1.0 + w

    dw = (dy_fp32 * x_hat).sum(dim=0)
    db = dy_fp32.sum(dim=0)

    dy_w = dy_fp32 * w.unsqueeze(0)
    mean_dy_w = dy_w.mean(dim=-1, keepdim=True)
    mean_dy_w_xhat = (dy_w * x_hat).mean(dim=-1, keepdim=True)
    dx = rstdevs * (dy_w - mean_dy_w - x_hat * mean_dy_w_xhat)

    return dx.to(inp_dtype), dw.to(weight.dtype), db.to(weight.dtype)


def apply_musa_te_layernorm_patch():
    """Replace TE's stubbed MUSA ``layernorm_fwd``/``layernorm_bwd`` bindings. Idempotent."""
    global _LN_PATCHED
    if _LN_PATCHED:
        return

    try:
        import transformer_engine.pytorch.cpp_extensions as te_cpp
        import transformer_engine.pytorch.ops.basic.layer_norm as te_ln
        import transformer_engine_torch as te_torch
    except ImportError:
        return

    te_ln.layernorm_fwd = _native_layernorm_fwd
    te_ln.layernorm_bwd = _native_layernorm_bwd

    for mod in (te_torch, te_cpp):
        mod.layernorm_fwd = _native_layernorm_fwd
        mod.layernorm_bwd = _native_layernorm_bwd
    _LN_PATCHED = True
    if is_rank_0():
        logger.info(
            "[Megatron-LM-FL][MUSA] Patched transformer_engine LayerNorm "
            "(layernorm_fwd/layernorm_bwd) with native-torch implementations."
        )


def _shift_gamma(weight):
    return (weight.float() + 1.0).to(weight.dtype)


def apply_musa_te_rmsnorm_zero_centered_patch():
    """Make MUSA TE RMSNorm honor ``zero_centered_gamma``. Idempotent."""
    try:
        import transformer_engine.pytorch.cpp_extensions as te_cpp
        import transformer_engine.pytorch.ops.basic.rmsnorm as te_rms
        import transformer_engine_torch as te_torch
    except ImportError:
        return

    if getattr(te_torch.rmsnorm_fwd, "_flagscale_musa_patched", False):
        return

    orig_fwd, orig_bwd = te_torch.rmsnorm_fwd, te_torch.rmsnorm_bwd

    def rmsnorm_fwd(x, weight, eps, ln_out, quantizer, out_dtype, sm_margin, zero_centered_gamma):
        if zero_centered_gamma:
            weight = _shift_gamma(weight)
        return orig_fwd(x, weight, eps, ln_out, quantizer, out_dtype, sm_margin, False)

    def rmsnorm_bwd(dy, x, rsigma, weight, sm_margin, zero_centered_gamma):
        if zero_centered_gamma:
            weight = _shift_gamma(weight)
        return orig_bwd(dy, x, rsigma, weight, sm_margin, False)

    rmsnorm_fwd._flagscale_musa_patched = True
    for mod in (te_torch, te_cpp, te_rms):
        mod.rmsnorm_fwd = rmsnorm_fwd
        mod.rmsnorm_bwd = rmsnorm_bwd
    if is_rank_0():
        logger.info("[Megatron-LM-FL][MUSA] Patched TE RMSNorm to honor zero_centered_gamma.")


# ---------------------------------------------------------------------------
# Extra state, GroupedLinear stub, empty-bias GEMM fix
# ---------------------------------------------------------------------------


def apply_musa_te_extra_state_patch():
    """Skip empty ``_extra_state`` tensors when loading TE modules. Idempotent."""
    try:
        from transformer_engine.pytorch.module.base import TransformerEngineBaseModule
    except ImportError:
        return

    orig = TransformerEngineBaseModule.set_extra_state
    if getattr(orig, "_flagscale_musa_patched", False):
        return

    def set_extra_state(self, state):
        if isinstance(state, torch.Tensor) and state.numel() == 0:
            return
        return orig(self, state)

    set_extra_state._flagscale_musa_patched = True
    TransformerEngineBaseModule.set_extra_state = set_extra_state
    if is_rank_0():
        logger.info("[Megatron-LM-FL][MUSA] Patched TE set_extra_state to skip empty extra states.")


def apply_musa_te_grouped_linear_patch() -> None:
    """Provide ``musa_patch.mem_utils.MemMonitor`` stub for MT-TE GroupedLinear."""
    if "musa_patch" in sys.modules or importlib.util.find_spec("musa_patch") is not None:
        return

    # Only affected MT-TE builds import the optional monitor inside forward.
    # Do not create process-wide modules for TE builds without this dependency.
    try:
        from transformer_engine.pytorch.module.grouped_linear import _GroupedLinear
    except ImportError:
        return
    code = getattr(getattr(_GroupedLinear, "forward", None), "__code__", None)
    if code is None or "musa_patch.mem_utils" not in code.co_names:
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
    if is_rank_0():
        logger.info(
            "[Megatron-LM-FL][MUSA] Registered stub musa_patch.mem_utils.MemMonitor "
            "for TE GroupedLinear."
        )


def apply_musa_te_fix_empty_bias_patch():
    """Skip phantom bias-grad reduction when TE passes a 0-element bias tensor.

    In MT-TE ``general_gemm``, passing a 0-element ``bias`` tensor (which
    Megatron/TE does when ``disable_bias_linear=True``) still launches a
    ``ReduceABCKernel`` to compute a discarded bias gradient on every backward
    wgrad GEMM. Convert empty ``bias`` tensors to ``None`` before ``general_gemm``.
    """
    global _BIAS_PATCHED
    if _BIAS_PATCHED:
        return

    try:
        import transformer_engine.pytorch.cpp_extensions as te_cpp
        import transformer_engine.pytorch.cpp_extensions.gemm as te_gemm
        import transformer_engine.pytorch.module.layernorm_linear as te_lnl
        import transformer_engine.pytorch.module.layernorm_mlp as te_lnm
        import transformer_engine.pytorch.module.linear as te_lin
    except ImportError:
        return

    orig_general_gemm = te_gemm.general_gemm

    def _general_gemm_no_empty_bias(*args, **kwargs):
        bias = kwargs.get("bias", None)
        if bias is not None and bias.numel() == 0:
            kwargs["bias"] = None
        return orig_general_gemm(*args, **kwargs)

    te_gemm.general_gemm = _general_gemm_no_empty_bias
    te_cpp.general_gemm = _general_gemm_no_empty_bias
    for mod in (te_lnl, te_lnm, te_lin):
        if hasattr(mod, "general_gemm"):
            mod.general_gemm = _general_gemm_no_empty_bias

    _BIAS_PATCHED = True
    if is_rank_0():
        logger.info("[Megatron-LM-FL][MUSA] Skipping empty-bias reduction in TE general_gemm.")


# ---------------------------------------------------------------------------
# Userbuffers (tp_comm_overlap) fixes and trimming
# ---------------------------------------------------------------------------


class _SkippedUserbuffer:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise RuntimeError(
            f"userbuffer communicator '{self._name}' was skipped via MG_FL_MUSA_UB_SKIP "
            f"but is used ({attr}); remove it from MG_FL_MUSA_UB_SKIP"
        )


class _TexProxy:
    """Forwards to transformer_engine_torch, except skipped CommOverlap objects."""

    def __init__(self, tex):
        self._tex = tex

    def __getattr__(self, attr):
        return getattr(self._tex, attr)

    def _make(self, cls_name):
        real = getattr(self._tex, cls_name)

        def ctor(*args, **kwargs):
            if kwargs.get("num_comm_sm") == _SKIP_SENTINEL:
                return _SkippedUserbuffer(cls_name)
            return real(*args, **kwargs)

        return ctor

    @property
    def CommOverlap(self):  # noqa: N802 - mirrors the tex class name
        return self._make("CommOverlap")

    @property
    def CommOverlapP2P(self):  # noqa: N802
        return self._make("CommOverlapP2P")


def _ub_buffer_ranges(te_base):
    """[start, end) device address ranges of all live userbuffer buffers."""
    ranges = []
    for ub in (te_base._ub_communicators or {}).values():
        if isinstance(ub, _SkippedUserbuffer):
            continue
        buf = ub.get_buffer(None)
        start = buf.data_ptr()
        ranges.append((start, start + buf.numel() * buf.element_size()))
    return ranges


def apply_musa_ub_saved_ln_out_fix():
    """Stop LayerNormLinear/Linear from aliasing shared userbuffer views across layers.

    With ``tp_comm_overlap``, MT-TE's LayerNormLinear writes ``ln_out`` straight
    into the shared ``<ub_name>_fprop`` buffer and saves that view for backward,
    and ``ub_bulk_wgrad`` returns ``dgrad`` as a view of ``<ub_name>_wgrad``.
    Subsequent layers overwrite those shared buffers before backward consumes
    them. Clone any saved tensor or returned grad that lives inside a userbuffer.
    No-op when userbuffers are not initialized.
    """
    global _UB_SAVED_LN_OUT_FIXED
    if _UB_SAVED_LN_OUT_FIXED:
        return
    try:
        from transformer_engine.pytorch.module import base as te_base
        from transformer_engine.pytorch.module import layernorm_linear, linear
    except ImportError:
        return

    orig_prepare = layernorm_linear.prepare_for_saving
    cache = {"comms": None, "ranges": []}

    def _clone_if_in_ub(tensors):
        comms = te_base._ub_communicators
        if not comms:
            return tensors
        if cache["comms"] is not comms:
            cache["comms"], cache["ranges"] = comms, _ub_buffer_ranges(te_base)
        out = []
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                ptr = t.data_ptr()
                if any(lo <= ptr < hi for lo, hi in cache["ranges"]):
                    t = t.clone()
            out.append(t)
        return out

    def prepare_for_saving(*tensors):
        return orig_prepare(*_clone_if_in_ub(tensors))

    layernorm_linear.prepare_for_saving = prepare_for_saving

    def wrap_backward(fn_cls):
        orig_backward = fn_cls.backward

        def backward(ctx, *grad_outputs):
            grads = orig_backward(ctx, *grad_outputs)
            return tuple(_clone_if_in_ub(grads))

        fn_cls.backward = staticmethod(backward)

    wrap_backward(layernorm_linear._LayerNormLinear)
    wrap_backward(linear._Linear)
    _UB_SAVED_LN_OUT_FIXED = True


def apply_musa_ub_skip_patch():
    """Skip building userbuffer communicators listed in ``MG_FL_MUSA_UB_SKIP``."""
    global _UB_SKIP_PATCHED
    raw = option("MG_FL_MUSA_UB_SKIP", "")
    skip = [n.strip() for n in raw.split(",") if n.strip()]
    if _UB_SKIP_PATCHED or not skip:
        return
    try:
        from transformer_engine.pytorch.module import base as te_base
    except ImportError:
        return

    orig_initialize_ub = te_base.initialize_ub

    def initialize_ub(*args, ub_cfgs=None, **kwargs):
        cfgs = {k: dict(v) for k, v in (ub_cfgs or {}).items()}
        for name in skip:
            cfgs.setdefault(name, {})["num_sm"] = _SKIP_SENTINEL
        real_tex = te_base.tex
        te_base.tex = _TexProxy(real_tex)
        try:
            orig_initialize_ub(*args, ub_cfgs=cfgs, **kwargs)
        finally:
            te_base.tex = real_tex
        for name in skip:
            ub = te_base._ub_communicators.get(name)
            if isinstance(ub, _SkippedUserbuffer):
                ub._name = name
            else:
                raise RuntimeError(f"MG_FL_MUSA_UB_SKIP: unknown userbuffer name '{name}'")
        if is_rank_0():
            logger.info(f"[Megatron-LM-FL][MUSA] Skipped userbuffer communicators: {skip}")

    te_base.initialize_ub = initialize_ub
    _UB_SKIP_PATCHED = True
