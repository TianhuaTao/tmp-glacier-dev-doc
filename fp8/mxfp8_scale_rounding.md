# MXFP8 Scale Rounding Modes

Date: 2026-07-06

Status: Current reference / active design

## Scope

This note names the two MXFP8 scale-selection recipes that matter for OLMo:

- `floor`: the original OLMo behavior, also called OCP-style floor scaling in
  local discussion.
- `rceil`: the round-up scale recipe described by the Mishra et al. MXFP8
  paper and used by TransformerEngine/Megatron-LM MXFP8 paths.

Both recipes still use the same MXFP8 storage shape: E4M3 payload values with an
E8M0 scale per 32-value block. The difference is only how the E8M0 scale is
chosen before quantizing the block.

## Terms

`floor` chooses the block scale from the exponent binade of the block absolute
maximum. For E4M3 payloads, the original OLMo floor path does:

```text
scale_exp = floor(log2(amax)) - 8
scale = 2 ** scale_exp
```

This maps the block maximum to the largest E4M3 power-of-two binade, `2 ** 8`.
Because finite E4M3 reaches 448, not just 256, this can be more precise for
some blocks. It can also allow `amax / scale > 448`, which means the conversion
to E4M3 may saturate the largest values.

`rceil` chooses the smallest power-of-two scale that can represent the block
absolute maximum without E4M3 saturation:

```text
scale_exp = ceil(log2(amax / 448))
scale = 2 ** scale_exp
```

Equivalently, this rounds up the raw scale `amax / fp8_max` to E8M0. It usually
uses a scale that is the same as `floor`, but when the block maximum sits above
448 within the selected binade, `rceil` uses the next scale and avoids clipping.

Example:

```text
amax = 500

floor: scale = 1, amax / scale = 500, clips to 448
rceil: scale = 2, amax / scale = 250, no clipping
```

## Current OLMo Behavior

Primary code:

- `OLMo-core/src/olmo_core/nn/moe/v2/fp8.py`
- `OLMo-core/src/olmo_core/kernels/mxfp8_utils.py`
- `OLMo-core/src/olmo_core/mxfp8_config.py`

OLMo now supports both recipes in the MXFP8 quantization helpers. The runtime
default is resolved once from:

```text
OLMO_MXFP8_SCALE_MODE=floor|rceil
```

The env var is read when `olmo_core` is imported via `olmo_core.mxfp8_config`.
Changing the env var later in the same process does not change the default. This
is deliberate: scale rounding is a numerical run policy and should not drift
mid-run.

The default is now `rceil`, matching the paper/TransformerEngine/Megatron
behavior. To recover the old OLMo/OCP-style behavior, set:

```text
OLMO_MXFP8_SCALE_MODE=floor
```

before importing `olmo_core`.

`MoERowwiseFP8Config.scale_mode` mirrors the resolved default for visibility and
validation. It is not a per-call knob. If config says a different mode than the
import-time env default, validation fails and asks the caller to set
`OLMO_MXFP8_SCALE_MODE` before import.

The Q/DQ implementation backend is controlled independently and remains optional:

```text
OLMO_MXFP8_QDQ_BACKEND=olmo|te
OLMO_MXFP8_Q_BACKEND=olmo|te
OLMO_MXFP8_DQ_BACKEND=olmo|te
```

The default backend is `olmo`, which uses OLMo's Triton/PyTorch implementation
and has no TransformerEngine dependency. The legacy value `triton` is accepted
as an alias for `olmo`. If `te` is requested, OLMo calls TransformerEngine for
that Q or DQ operation. Requested TE is fail-closed: if TransformerEngine is not
installed/importable or the call is not supported by the TE wrapper, OLMo raises
instead of silently falling back to the OLMo backend.

## External Reference Behavior

TransformerEngine `MXFP8BlockScaling` defaults to E4M3 and computes the E8M0
scale from:

```text
amax * (1 / fp8_max)
```

then converts that value to E8M0 with round-toward-positive-infinity behavior.
In the local reference tree, the relevant code is in:

- `ref/TransformerEngine/transformer_engine/common/recipe/__init__.py`
- `ref/TransformerEngine/transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh`
- `ref/TransformerEngine/transformer_engine/common/util/ptx.cuh`

Megatron-LM training delegates the MXFP8 recipe to TransformerEngine through
`MXFP8BlockScaling`. Its inference MXFP8 quantizer explicitly documents and
tests the same round-up behavior:

- `ref/Megatron-LM/megatron/core/fp8_utils.py`
- `ref/Megatron-LM/megatron/core/inference/quantization/mxfp8_quantize.py`
- `ref/Megatron-LM/tests/unit_tests/inference/test_mxfp8_utils.py`

## Implementation Notes

The public mode names are:

```python
class MoERowwiseFP8ScaleMode(StrEnum):
    floor = "floor"
    rceil = "rceil"
```

The quantization helpers accept an optional explicit `scale_mode` argument for
tests and benchmarks. Normal call sites leave it unset and inherit the
import-time default. This keeps scaled-mm wrappers and callers from needing to
know which rounding policy is active.

The TE backend is only valid for `rceil`; TransformerEngine does not provide the
OCP-style floor recipe. With the default `olmo` backend, both `floor` and
`rceil` use OLMo's implementation. With an explicit `te` backend request,
`floor` raises instead of silently falling back.

## Tests And Benchmarks

Focused tests should cover scale bytes and dequantized values around saturation
boundaries:

- zero blocks
- ordinary values where `floor` and `rceil` agree
- values such as `amax = 500` where `floor` clips and `rceil` should not
- larger values that require several exponent increments
- torch fallback and Triton CUDA path agreement for each mode

These tests should assert the scale-selection semantics directly, not only final
training loss, because the two modes intentionally differ only on boundary
blocks.

Current local test:

- `OLMo-core/src/test/nn/moe/mxfp8_scale_mode_test.py`

Benchmark harness:

- `OLMo-core/src/test/nn/moe/mxfp8_scale_mode_bench.py`

The benchmark compares:

- OLMo `floor`
- OLMo `rceil`
- upstream Triton `triton_kernels.numerics_details.mxfp`
- torchao eager/compiled MXFP8 helpers when importable
- TransformerEngine `rceil` when TE is available

It reports precision/error metrics, saturation rate, scale range, storage size,
byte equality against TE, and, only when invoked with `--speed`, CUDA timings.

Local B300 timing snapshots from 2026-07-06 used:

```text
CUDA_VISIBLE_DEVICES=0
PYTHONPATH=/workspace/ref/ao-main:/tmp/triton_kernels_test:src:$PYTHONPATH
python src/test/nn/moe/mxfp8_scale_mode_bench.py \
  --rows <rows> --cols 4096 --dtype bf16 --warmup 3 --repeat 5 --speed
```

All matching `rceil` baselines were byte-exact for qdata and scales against
OLMo rceil in these runs.

| Shape | OLMo rceil Q | TE rceil Q | upstream Triton rceil Q | torchao compiled rceil Q | OLMo DQ fp32 | TE DQ fp32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 0.0737 ms | 0.0513 ms | 0.1245 ms | 0.0823 ms | 0.0703 ms | 0.0634 ms |
| 32768 x 4096 | 0.0809 ms | 0.0663 ms | 0.0852 ms | 0.1056 ms | 0.1179 ms | 0.1214 ms |
| 131072 x 4096 | 0.2894 ms | 0.2423 ms | 0.3138 ms | 0.3888 ms | 0.4354 ms | 0.4405 ms |

Interpretation:

- Keep OLMo as the default implementation: it is dependency-free, byte-exact
  with TE for `rceil`, faster than upstream Triton and torchao compiled on the
  larger shapes tested, and close enough to TE to keep as the stable path.
- Keep TE behind an explicit backend env var for users who want the fastest Q
  path and have TransformerEngine installed.
- OLMo DQ is effectively tied with TE at larger row counts in these snapshots.
