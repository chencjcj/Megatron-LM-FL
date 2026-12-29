# Copyright (c) 2026, BAAI. All rights reserved.
"""MUSA collective runtime patches (MCCL eager init & serialized TE TP comms).

- ``apply_musa_eager_comm_init_patch`` (opt-in via ``FLAGSCALE_MUSA_EAGER_COMM_INIT=1``):
  warm every model-parallel communicator right after group setup before device
  memory fills up.
- ``apply_musa_serial_tp_comm_patch`` (opt-in via ``FLAGSCALE_MUSA_SERIAL_TP_COMM=1``):
  force ``async_op=False`` on MT-TE TP collectives to avoid SM contention with
  persistent mublas GEMMs on MTT S5000.
"""

import logging
import sys
from functools import wraps

import torch

from megatron.plugin.mthreads._env import is_rank_0

logger = logging.getLogger(__name__)

_EAGER_COMM_PATCHED = False


def _warm_groups():
    from megatron.core import parallel_state as ps
    from megatron.plugin.platform import get_platform

    platform = get_platform()
    dev_idx = torch.musa.current_device() if hasattr(torch, "musa") else torch.cuda.current_device()
    t = torch.zeros(1, device=torch.device(platform.device_name(), dev_idx))
    seen = set()
    warmed = 0
    for name in sorted(vars(ps)):
        group = getattr(ps, name)
        if not isinstance(group, torch.distributed.ProcessGroup) or "GLOO" in name:
            continue
        if torch.distributed.get_backend(group) == "gloo" or id(group) in seen:
            continue
        seen.add(id(group))
        torch.distributed.all_reduce(t, group=group)
        warmed += 1
    torch.distributed.all_reduce(t)
    # Pipeline p2p: MCCL connects send/recv channels and allocates their buffers
    # lazily. Exchange with both ring neighbours as the interleaved schedule does.
    if ps.get_pipeline_model_parallel_world_size() > 1:
        group = ps.get_pipeline_model_parallel_group()
        nxt = ps.get_pipeline_model_parallel_next_rank()
        prv = ps.get_pipeline_model_parallel_prev_rank()
        bufs = [torch.zeros(1, device=t.device) for _ in range(2)]
        ops = [
            torch.distributed.P2POp(torch.distributed.isend, t, nxt, group),
            torch.distributed.P2POp(torch.distributed.irecv, bufs[0], prv, group),
            torch.distributed.P2POp(torch.distributed.isend, t, prv, group),
            torch.distributed.P2POp(torch.distributed.irecv, bufs[1], nxt, group),
        ]
        for req in torch.distributed.batch_isend_irecv(ops):
            req.wait()
        warmed += 1
    t.cpu()  # wait for the collectives
    if torch.distributed.get_rank() == 0:
        logger.info(
            f"[Megatron-LM-FL][MUSA] Eager communicator init: warmed {warmed} process groups."
        )


def apply_musa_eager_comm_init_patch():
    """Warm all model-parallel communicators right after ``initialize_model_parallel``."""
    global _EAGER_COMM_PATCHED
    if _EAGER_COMM_PATCHED:
        return
    from megatron.core import parallel_state as ps

    orig = ps.initialize_model_parallel

    def initialize_model_parallel(*args, **kwargs):
        out = orig(*args, **kwargs)
        _warm_groups()
        return out

    ps.initialize_model_parallel = initialize_model_parallel
    _EAGER_COMM_PATCHED = True


def apply_musa_serial_tp_comm_patch() -> bool:
    """Force ``async_op=False`` on TE's TP collectives so they don't contend with GEMMs."""
    try:
        import transformer_engine.pytorch.distributed as te_dist
    except ImportError:
        return False

    def _wrap_sync(fn):
        @wraps(fn)
        def _sync_fn(*args, **kwargs):
            # MT-TE takes async_op third, followed by an optional gather quantizer.
            if len(args) >= 3:
                args = (*args[:2], False, *args[3:])
            else:
                kwargs["async_op"] = False
            return fn(*args, **kwargs)

        _sync_fn._flagscale_musa_serial_tp = True
        return _sync_fn

    ready = False
    patched = False
    for name in ("gather_along_first_dim", "reduce_scatter_along_first_dim", "allreduce"):
        orig = getattr(te_dist, name, None)
        if not callable(orig):
            continue
        ready = True
        if getattr(orig, "_flagscale_musa_serial_tp", False) is True:
            wrapped = orig
        else:
            wrapped = _wrap_sync(orig)
            setattr(te_dist, name, wrapped)
            patched = True
        # New imports pick up the wrapper from te_dist. Rebind only stale
        # aliases, not unrelated implementations that happen to share a name.
        for module in ("layernorm_linear", "layernorm_mlp", "linear"):
            mod = sys.modules.get(f"transformer_engine.pytorch.module.{module}")
            if getattr(mod, name, None) is wrapped.__wrapped__:
                setattr(mod, name, wrapped)
                patched = True

    if patched and is_rank_0():
        logger.info("[Megatron-LM-FL][MUSA] Serialized TE TP collectives.")
    return ready
