# MUSA compatibility and opt-in optimizations

MUSA implementations live under `megatron/plugin/mthreads` and are selected by
Megatron's vendor override registry. `PlatformMUSA.apply_runtime_patches()` installs
third-party compatibility adapters during `initialize_megatron()`. Other platforms
keep their implementations. Library users that do not call the training initializer
must call the platform hook before constructing models.

These are **experimental, workload-dependent optimizations**, not a claim of a
universal speedup. Keep all performance flags unset for the reference run. Configure
flags before initialization; changing them after modules or checkpoint graphs have
been created is not supported. Repeated installation is supported, including a
retry after an installation error, but is not a mechanism for switching backends.

## Compatibility fixes versus performance options

The MUSA initialization hook installs TE compatibility fixes for LayerNorm,
zero-centered RMSNorm, empty extra state, empty GEMM bias, GroupedLinear's optional
memory monitor, and saved userbuffer views. Optional dependencies may be unavailable;
inspect startup logs to confirm which adapters were installed.

## Fused operators

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_CE_IMPL` | `native` | `native`, `triton`, or `fused_output`; fused output computes projection/CE in row chunks during supported training postprocessing. |
| `MG_FL_MUSA_CE_CHUNK_ROWS` | `2048` | Positive integer; smaller chunks reduce logits memory but add launches. |
| `MG_FL_MUSA_TRITON_SWIGLU` | preset | Triton unweighted SwiGLU when supported. |
| `MG_FL_MUSA_TRITON_WEIGHTED_SWIGLU` | off | Enable weighted SwiGLU separately (also enables the common SwiGLU helper). |

- Triton CE backward preserves caller-owned logits. Fused-output CE may still reuse its private, freshly
  recomputed chunk buffer in backward; that buffer is not shared with the caller.
- Fused-output CE is training-only, requires labels, and does not replace a caller's
  output processor, deferred embedding wgrad, gathered output or inference/muP paths. Test sequence parallelism, tied
  output weights, and the actual tensor-parallel group used by the workload.

## Environment variables

`MG_FL_MUSA_PROFILE=s5000_moe` selects experimental BF16 defaults for available
features only. It never loads extra operators. Use identical options on every rank.
Explicit `MG_FL_MUSA_*` values override legacy `FLAGSCALE_MUSA_*` aliases and
profile defaults. `MG_FL_MUSA_S5000_OPT=1` selects only options marked `preset`.

Boolean options accept `1`, `true`, or `yes` (case insensitive); explicit `0`
disables the option even when its default comes from the preset.

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_UB_SKIP` | unset | Comma-separated userbuffer communicator names; only skip buffers the workload does not use. |

## Compatibility

Private library APIs are version sensitive. Record dependency versions alongside
results and recheck compatibility after upgrading Transformer Engine.

## Regression tests

Run the plugin tests on two MUSA devices from the repository root:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest \
  tests/unit_tests/test_mthreads_*.py
```

The CPU tests use mock libraries and Torch reference implementations. They do not
validate Triton kernels, distributed collectives or training throughput.
