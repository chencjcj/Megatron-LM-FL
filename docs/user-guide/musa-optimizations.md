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

Boolean options accept `1`, `true`, or `yes` (case insensitive); explicit `0`
disables the option even when its default comes from the preset.

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `FLAGSCALE_MUSA_S5000_OPT` | off | Enables only the preset members listed below; does not select all optimized backends. |
| `FLAGSCALE_MUSA_GDN_IMPL` | `torch` | `torch` fallback or `fla`; the latter requires a compatible flash-linear-attention installation. |
| `FLAGSCALE_MUSA_ATTN_BACKEND` | `sdpa` | `sdpa`, `fla`, or `fla_s5000`; handles head dimensions above the native limit and packed multi-segment inputs. |
| `FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE` | off | Cache for supported FLA attention checkpoint paths; measure retained memory as well as recompute savings. |
| `FLAGSCALE_MUSA_CE_IMPL` | `native` | `native`, `triton`, or `fused_output`; fused output computes projection/CE in row chunks during supported training postprocessing. |
| `FLAGSCALE_MUSA_CE_CHUNK_ROWS` | `2048` | Positive integer; smaller chunks reduce logits memory but add launches. |
| `FLAGSCALE_MUSA_CE_INPLACE` | deprecated | Ignored with a `FutureWarning` when the Triton CE path is used. Backward always allocates separate gradients to preserve saved logits for retained graphs and other consumers. |
| `FLAGSCALE_MUSA_MOE_DEDUP_A2A` | off | Send each token once per destination EP rank. Requires expert TP=1, EP>1, no capacity/drop-and-pad, no permutation fusion or quantization padding. |
| `FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM` | off | Triton CSR expand/sum helpers for the deduplicated dispatcher; requires Triton. |
| `FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE` | off | Gather/FP32-sum unpermute for supported uniform-top-k inputs; unsupported modes delegate to core. |
| `FLAGSCALE_MUSA_TRITON_SWIGLU` | preset | Triton unweighted SwiGLU when supported. |
| `FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU` | off | Enable weighted SwiGLU separately (also enables the common SwiGLU helper). |
| `FLAGSCALE_MUSA_FUSED_ATTN_GATE` | preset | Fused output gate. |
| `FLAGSCALE_MUSA_FLA_CONFIGS` | preset | Pin GDN launch configurations tuned for S5000; requires GDN backend `fla`. |
| `FLAGSCALE_MUSA_FLA_UNFUSED_KKT_SOLVE` | preset | Explicit unfused KKT + triangular solve adapter; requires GDN backend `fla`, independently of config pinning. |
| `FLAGSCALE_MUSA_GDN_IN_KERNEL_FUSE` | preset | GDN preparation fusions; active only for the supported FLA implementation. |
| `FLAGSCALE_MUSA_GDN_FUSED_GATED_NORM` | preset | Fused gated RMSNorm. |
| `FLAGSCALE_MUSA_EAGER_COMM_INIT` | off | Communicator warmup; includes startup cost, not just steady-state timing. |
| `FLAGSCALE_MUSA_SERIAL_TP_COMM` | preset | Force supported TE TP collectives synchronous; may improve stability but can reduce overlap. |
| `FLAGSCALE_MUSA_UB_SKIP` | unset | Comma-separated userbuffer communicator names; only skip buffers the workload does not use. |
| `FLAGSCALE_PREALLOC_CPU_GRADS` | off | Preallocate host gradient buffers for hybrid CPU offload. Uses the optimizer's pinned-memory setting. This option accepts `1`. |

`FLAGSCALE_MUSA_S5000_OPT=1` does **not** select `GDN_IMPL=fla`, an FLA attention
backend, CE fusion, MoE deduplication, weighted SwiGLU, eager communicator warmup,
or CPU-gradient preallocation. Enable and validate these
individually before combining them.

## Supported-path boundaries

- SDPA causal fallback requires equal query/key sequence lengths. Unsupported
  attention features (such as window/ALiBi combinations) must not silently change
  semantics. S5000 kernels have additional shape constraints and delegate when
  unsupported; fixed-length kernels require sequence length divisible by 128 and
  supported power-of-two head dimensions no larger than 256.
- Triton CE backward preserves caller-owned logits, including with the legacy
  in-place flag enabled. Fused-output CE may still reuse its private, freshly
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

From the Megatron-LM-FL repository root, use the normal distributed pytest runner:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest \
  tests/unit_tests/test_mthreads_overrides.py \
  tests/unit_tests/test_mthreads_cross_entropy.py \
  tests/unit_tests/test_mthreads_dedup_dispatcher.py \
  tests/unit_tests/test_mthreads_runtime_patches.py \
  tests/unit_tests/test_mthreads_gdn_adapter.py \
  tests/unit_tests/test_mthreads_s5000.py \
  tests/unit_tests/test_mthreads_qwen35_moe.py
```

Check actual test filenames in the checkout when carrying individual PRs. The new
root-level `test_mthreads_*` files match the `core` test target
`tests/unit_tests/test_*.py` in `.flagcicd/project.yaml`, rather than relying on the
MUSA-ignored `plugin/framework`, `transformer`, or `ssm` test directories. Retain
platform skips for genuine hardware-only cases. Review the generated CI plan and
per-rank results: a green job containing only skips is not validation.

The standard conftest downloads fixtures under `/opt/data` when missing. These
focused tests do not need model datasets; for an isolated local run, use
`--noconftest -o addopts=''` and ensure the test's explicit distributed/device setup
is used. This does not replace the normal CI invocation.

For a CPU-only contract run (no accelerator kernels or collectives), from this
repository root:

```bash
PYTHONPATH="$PWD" python -m pytest --noconftest -o addopts='' \
  tests/unit_tests/test_mthreads_overrides.py \
  tests/unit_tests/test_mthreads_cross_entropy.py \
  tests/unit_tests/test_mthreads_dedup_dispatcher.py \
  tests/unit_tests/test_mthreads_runtime_patches.py \
  tests/unit_tests/test_mthreads_gdn_adapter.py \
  tests/unit_tests/test_mthreads_qwen35_moe.py \
  -k 'not gdn_reuse and not direct_musa and not strided and not partial_chunk and not distributed_values and not gather_distributed'
```

The retained-graph CPU tests substitute Torch implementations for the CE kernels;
they validate storage ownership and autograd lifetime, not Triton numerical
correctness. The device tests also check repeated backward and unchanged logits.
Do not treat deselected device tests as passes.

## Qwen3.5-122B-A10B benchmark adapters

`megatron.plugin.mthreads.qwen35_moe` is a separate **benchmark-only** integration.
The S5000 preset alone does not install it. Use the dedicated FlagScale example
`examples/qwen35/train_s5000.py` in a fresh process. It requires BF16,
TP4/PP2/EP8/ETP1/DP8, no shared-expert overlap, one layer per checkpoint and
FLA 0.6.0. The caller supplies the attention class; the plugin has no dependency
on FlagScale. Its adapters change QKV and expert layouts in memory before the
optimizer takes its master copy. They do not implement state export or resume.

The two derived FLA implementations (`reuse.py`, `solve.py`) are distributed
under the accompanying `qwen35_moe/LICENSE.fla`. `coverage_ops` requires
FlagGems and is not installed on the vendor baseline. See the example README
for the supported launch and validation procedure.

## Required upstream validation matrix

Before declaring production support, attach evidence for:

1. **Reference vs optimized numerics:** outputs, input/parameter/router gradients,
   and optimizer updates; BF16/FP32, noncontiguous inputs and empty routing ranks.
2. **Distributed cases:** TP/EP groups greater than one, sequence parallelism,
   shared experts, and repeated microbatches (including checkpoint backward).
3. **Attention/GDN:** fixed and packed sequences, GQA, supported head dimensions,
   full/selective recompute, all requested backend/feature combinations.
4. **FP8:** multi-step amax/scale history and memory stability; frozen and trainable
   model parts. Do not infer this from a BF16 smoke test.
5. **CPU offload:** gradients present/absent on consecutive steps, preallocation
   on/off, checkpoint save/resume, and equivalent parameter updates.
6. **Other platforms:** no MUSA override selection or new dependency/import failures.
7. **Cross-repository integration:** FlagScale and Megatron-LM-FL exact SHAs tested
   together. FlagScale's optional initialization hook is backward compatible, but
   an older Megatron checkout does not gain these features from that fact alone.

## Performance evidence template

Record device model/count, driver, Python, PyTorch/torch_musa, Triton, TE build/ref,
FLA build/ref, both repository SHAs, model/dataset, sequence lengths, batch sizes,
TP/PP/EP/CP, precision, and every optimization flag. Compare identical workloads:

| Variant | Warmup / measured steps | Median step time | Tokens/s | Peak allocated / reserved memory | Loss / gradient comparison |
| --- | --- | --- | --- | --- | --- |
| Reference, performance options off | record | measure | measure | measure | baseline |
| One optimization enabled | same | measure | measure | measure | report tolerances/errors |
| Combined configuration | same | measure | measure | measure | report tolerances/errors |

Report compilation/autotuning separately from steady state, and synchronize device
work when timing. Include variability, failed/unsupported configurations, and
reproducible launch commands. No speedup is claimed by this document.

Keep model-specific placement plans, PCI bus lists, checkpoint paths and load-only
benchmark patches out of the generic PR. Submit compatibility fixes, lifecycle
hooks, operators, and distributed algorithms as independently tested changes;
create draft PRs and do not rewrite a shared branch to obtain that split.
