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

## Attention and GDN

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_GDN_IMPL` | `torch` | `torch` fallback or `fla`; the latter requires a compatible flash-linear-attention installation. |
| `MG_FL_MUSA_ATTN_BACKEND` | `sdpa` | `sdpa`, `fla`, or `fla_s5000`; handles head dimensions above the native limit and packed multi-segment inputs. |
| `MG_FL_MUSA_ATTN_RECOMPUTE_CACHE` | off | Cache for supported FLA attention checkpoint paths; measure retained memory as well as recompute savings. |
| `MG_FL_MUSA_FUSED_ATTN_GATE` | preset | Fused output gate. |
| `MG_FL_MUSA_FLA_CONFIGS` | preset | Pin GDN launch configurations tuned for S5000; requires GDN backend `fla`. |
| `MG_FL_MUSA_FLA_UNFUSED_KKT_SOLVE` | preset | Explicit unfused KKT + triangular solve adapter; requires GDN backend `fla`, independently of config pinning. |
| `MG_FL_MUSA_GDN_IN_KERNEL_FUSE` | preset | GDN preparation fusions; active only for the supported FLA implementation. |
| `MG_FL_MUSA_GDN_FUSED_GATED_NORM` | preset | Fused gated RMSNorm. |

- SDPA causal fallback requires equal query/key sequence lengths. Unsupported
  attention features (such as window/ALiBi combinations) must not silently change
  semantics. S5000 kernels have additional shape constraints and delegate when
  unsupported; fixed-length kernels require sequence length divisible by 128 and
  supported power-of-two head dimensions no larger than 256.
- The explicit unfused GDN adapter checks FLA helper signatures and imported aliases
  before installation. It does not change FLA's `IS_INTEL` hardware flag. The API
  shape is based on FLA 0.6.0 source; this is **not** a certification of numerical
  compatibility with every 0.6.0 build or with the repository's default FLA pin.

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

## Attention and GDN

| Variable | Default | Purpose / restrictions |
| --- | --- | --- |
| `MG_FL_MUSA_GDN_IMPL` | `torch` | `torch` fallback or `fla`; the latter requires a compatible flash-linear-attention installation. |
| `MG_FL_MUSA_ATTN_BACKEND` | `sdpa` | `sdpa`, `fla`, or `fla_s5000`; handles head dimensions above the native limit and packed multi-segment inputs. |
| `MG_FL_MUSA_ATTN_RECOMPUTE_CACHE` | off | Cache for supported FLA attention checkpoint paths; measure retained memory as well as recompute savings. |
| `MG_FL_MUSA_FUSED_ATTN_GATE` | preset | Fused output gate. |
| `MG_FL_MUSA_FLA_CONFIGS` | preset | Pin GDN launch configurations tuned for S5000; requires GDN backend `fla`. |
| `MG_FL_MUSA_FLA_UNFUSED_KKT_SOLVE` | preset | Explicit unfused KKT + triangular solve adapter; requires GDN backend `fla`, independently of config pinning. |
| `MG_FL_MUSA_GDN_IN_KERNEL_FUSE` | preset | GDN preparation fusions; active only for the supported FLA implementation. |
| `MG_FL_MUSA_GDN_FUSED_GATED_NORM` | preset | Fused gated RMSNorm. |

- SDPA causal fallback requires equal query/key sequence lengths. Unsupported
  attention features (such as window/ALiBi combinations) must not silently change
  semantics. S5000 kernels have additional shape constraints and delegate when
  unsupported; fixed-length kernels require sequence length divisible by 128 and
  supported power-of-two head dimensions no larger than 256.
- The explicit unfused GDN adapter checks FLA helper signatures and imported aliases
  before installation. It does not change FLA's `IS_INTEL` hardware flag. The API
  shape is based on FLA 0.6.0 source; this is **not** a certification of numerical
  compatibility with every 0.6.0 build or with the repository's default FLA pin.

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
