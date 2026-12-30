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

## MoE routing

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_MOE_DEDUP_A2A` | off | Send each token once per destination EP rank. Requires expert TP=1, EP>1, no capacity/drop-and-pad, no permutation fusion or quantization padding. |
| `MG_FL_MUSA_MOE_DEDUP_GATHER_SUM` | off | Triton CSR expand/sum helpers for the deduplicated dispatcher; requires Triton. |
| `MG_FL_MUSA_MOE_GATHER_UNPERMUTE` | off | Gather/FP32-sum unpermute for supported uniform-top-k inputs; unsupported modes delegate to core. |

- The dedup dispatcher initializes shared experts on the original unpermuted input.
  Lifecycle/gradient probe tests do not substitute for an end-to-end run with real
  `SharedExpertMLP` stream overlap.

## Regression tests

Run the plugin tests on two MUSA devices from the repository root:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest \
  tests/unit_tests/test_mthreads_*.py
```

The CPU tests use mock libraries and Torch reference implementations. They do not
validate Triton kernels, distributed collectives or training throughput.
