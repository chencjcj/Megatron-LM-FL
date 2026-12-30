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
memory monitor, and saved userbuffer views. It also installs a native Torch DSA
Hadamard fallback and selects the attention/GDN adapters below. These fixes do not
require the throughput preset. Dependency-specific adapters may be unavailable;
inspect startup logs rather than assuming every patch was installed.

Native Torch fallbacks are portability paths, not necessarily faster kernels.
Prefer upstream fixes in TransformerEngine-FL/FLA when available, then retire the
corresponding compatibility adapter after validating the replacement version.

## Environment variables

`MG_FL_MUSA_PROFILE=s5000_moe` opts into the packed BF16 MoE benchmark settings:
S5000 preset, FLA GDN, `fla_s5000` attention with recompute cache, fused-output CE,
deduplicated A2A with gather-sum, gather unpermute, weighted SwiGLU and eager
communicator initialization. Explicit options below override profile defaults.
Use the same settings on every rank. Unset the profile for the defaults in the table.

The `MG_FL_MUSA_*` options take precedence over their legacy `FLAGSCALE_MUSA_*`
spellings. `FLAGSCALE_PREALLOC_CPU_GRADS` remains an alias for
`MG_FL_MUSA_PREALLOC_CPU_GRADS`. These options are read only by the MUSA backend.

Boolean options accept `1`, `true`, or `yes` (case insensitive); explicit `0`
disables the option even when its default comes from the preset.

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_S5000_OPT` | off | Enables only the preset members listed below; does not select all optimized backends. |
| `MG_FL_MUSA_GDN_IMPL` | `torch` | `torch` fallback or `fla`; the latter requires a compatible flash-linear-attention installation. |
| `MG_FL_MUSA_ATTN_BACKEND` | `sdpa` | `sdpa`, `fla`, or `fla_s5000`; handles head dimensions above the native limit and packed multi-segment inputs. |
| `MG_FL_MUSA_ATTN_RECOMPUTE_CACHE` | off | Cache for supported FLA attention checkpoint paths; measure retained memory as well as recompute savings. |
| `MG_FL_MUSA_CE_IMPL` | `native` | `native`, `triton`, or `fused_output`; fused output computes projection/CE in row chunks during supported training postprocessing. |
| `MG_FL_MUSA_CE_CHUNK_ROWS` | `2048` | Positive integer; smaller chunks reduce logits memory but add launches. |
| `MG_FL_MUSA_MOE_DEDUP_A2A` | off | Send each token once per destination EP rank. Requires expert TP=1, EP>1, no capacity/drop-and-pad, no permutation fusion or quantization padding. |
| `MG_FL_MUSA_MOE_DEDUP_GATHER_SUM` | off | Triton CSR expand/sum helpers for the deduplicated dispatcher; requires Triton. |
| `MG_FL_MUSA_MOE_GATHER_UNPERMUTE` | off | Gather/FP32-sum unpermute for supported uniform-top-k inputs; unsupported modes delegate to core. |
| `MG_FL_MUSA_TRITON_SWIGLU` | preset | Triton unweighted SwiGLU when supported. |
| `MG_FL_MUSA_TRITON_WEIGHTED_SWIGLU` | off | Enable weighted SwiGLU separately (also enables the common SwiGLU helper). |
| `MG_FL_MUSA_FUSED_ATTN_GATE` | preset | Fused output gate. |
| `MG_FL_MUSA_FLA_CONFIGS` | preset | Pin GDN launch configurations tuned for S5000; requires GDN backend `fla`. |
| `MG_FL_MUSA_FLA_UNFUSED_KKT_SOLVE` | preset | Explicit unfused KKT + triangular solve adapter; requires GDN backend `fla`, independently of config pinning. |
| `MG_FL_MUSA_GDN_IN_KERNEL_FUSE` | preset | GDN preparation fusions; active only for the supported FLA implementation. |
| `MG_FL_MUSA_GDN_FUSED_GATED_NORM` | preset | Fused gated RMSNorm. |
| `MG_FL_MUSA_EAGER_COMM_INIT` | off | Communicator warmup; includes startup cost, not just steady-state timing. |
| `MG_FL_MUSA_SERIAL_TP_COMM` | preset | Force supported TE TP collectives synchronous; may improve stability but can reduce overlap. |
| `MG_FL_MUSA_UB_SKIP` | unset | Comma-separated userbuffer communicator names; only skip buffers the workload does not use. |
| `MG_FL_MUSA_PREALLOC_CPU_GRADS` | off | Preallocate host gradient buffers for hybrid CPU offload. Uses the optimizer's pinned-memory setting. This option accepts `1`. |

`MG_FL_MUSA_S5000_OPT=1` does **not** select `GDN_IMPL=fla`, an FLA attention
backend, CE fusion, MoE deduplication, weighted SwiGLU, eager communicator warmup,
or CPU-gradient preallocation. Enable and validate these
individually before combining them.

## Supported-path boundaries

- SDPA causal fallback requires equal query/key sequence lengths. Unsupported
  attention features (such as window/ALiBi combinations) must not silently change
  semantics. S5000 kernels have additional shape constraints and delegate when
  unsupported; fixed-length kernels require sequence length divisible by 128 and
  supported power-of-two head dimensions no larger than 256.
- Triton CE backward preserves caller-owned logits. Fused-output CE may still reuse its private, freshly
  recomputed chunk buffer in backward; that buffer is not shared with the caller.
- Fused-output CE is training-only, requires labels, and does not replace a caller's
  output processor, deferred embedding wgrad, gathered output or inference/muP paths. Test sequence parallelism, tied
  output weights, and the actual tensor-parallel group used by the workload.
- The dedup dispatcher initializes shared experts on the original unpermuted input.
  Lifecycle/gradient probe tests do not substitute for an end-to-end run with real
  `SharedExpertMLP` stream overlap.
- The explicit unfused GDN adapter checks FLA helper signatures and imported aliases
  before installation. It does not change FLA's `IS_INTEL` hardware flag. The API
  shape is based on FLA 0.6.0 source; this is **not** a certification of numerical
  compatibility with every 0.6.0 build or with the repository's default FLA pin.
- TE/FLA private APIs are version sensitive. Record exact dependency versions and
  commits with every result; successful imports alone do not establish support.

## Regression tests

Run the plugin tests on two MUSA devices from the repository root:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest \
  tests/unit_tests/test_mthreads_*.py
```

The CPU tests use mock libraries and Torch reference implementations. They do not
validate Triton kernels, distributed collectives or training throughput.
