# Two-Chunk MXFP8 Quantization for Rowwise FP8 Up/Gate Saves

Date: 2026-05-12

Status: Decision record / tuning TODOs

## Context

The rowwise FP8 fused autograd path can save activation memory by saving the
up/gate projection output as MXFP8 q/scales instead of bf16. The hot tensor in
the current debug shape is:

```text
up_gate: [81920, 6144] bf16
scales : [81920, 192]  e8m0, with block_size=32
```

This save-Q happens in recompute mode:

```text
forward:
  up/gate grouped-mm -> up_gate bf16
  save up_gate as MXFP8 q/scales
  swiglu + quantize -> down projection

backward:
  dequant saved up_gate q/scales -> up_gate bf16
  swiglu backward uses up_gate
  recompute bf16 swiglu(up_gate) for down Wgrad RHS
```

The memory win is real, but the first full-width quantization kernel generated
for `[81920, 6144]` was unexpectedly slow in training profiles.

## Profile Symptom

The full-width save-Q sometimes showed up as one slow Triton quantize kernel:

```text
_triton_mxfp8_quantize_dim0
shape: [81920, 6144]
time:  ~1.6 ms
grid:  <<<2560, 24, 1>>>
block: <<<128, 1, 1>>>
registers/thread: 136
theoretical occupancy: 18.75 %
```

Moving the quantization closer to the up/gate producer did not materially
change the runtime. In one profile the launch type changed from cooperative to
regular, but the duration stayed around 1.6 ms, so the main issue was not simply
that the input had fallen out of cache.

Autotune improved one full-width case to roughly 1.1 ms, but that was still far
slower than expected and did not remove the risk that a bad full-width
specialization appears again under training.

## Two-Chunk Result

Quantizing the `[up | gate]` tensor as two independent halves avoids the bad
wide specialization:

```text
first half : [81920, 3072]
second half: [81920, 3072]
```

Observed profile shape for each half:

```text
_triton_mxfp8_quantize_dim0
shape: [81920, 3072]
time:  ~144-151 us
grid:  <<<2560, 12, 1>>>
block: <<<128, 1, 1>>>
registers/thread: 56
theoretical occupancy: 56.25 %
```

Two half-width kernels were therefore much faster than one full-width kernel in
the problematic training profile.

## Why It Is Semantically Safe

MXFP8 row quantization computes one scale per contiguous 32-column block. If
the split boundary is block-aligned, quantizing `[M, 2H]` as two `[M, H]` halves
is byte-equivalent to quantizing the full row at once:

```text
H % 32 == 0
scales[:, :H/32]  come only from columns [0:H]
scales[:, H/32:]  come only from columns [H:2H]
```

This was verified with q/scales byte equality and dequantized max difference
`0.0` for the target shape. The helper still validates `block_size=32`, an even
last dimension, and a block-aligned split.

## Current Code Shape

Primary locations:

- `OLMo-core/src/olmo_core/kernels/mxfp8_utils.py`
  - `quantize_row_halves_to_mxfp8()`
  - broader Q/DQ autotune configs for the generic full-width kernels
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
  - `_RowwiseFP8DispatchExpertsCombineAutograd.forward()`
  - recompute-mode save-Q for `up_gate`

The helper is intentionally marked `@torch.compiler.disable`. The useful work
still runs in the two Triton quantize kernels, but keeping the Python slicing
outside Dynamo avoids an Inductor/Triton lowering failure seen when tracing
non-contiguous FP8 half views:

```text
'triton._C.libtriton.ir.builder' object has no attribute 'get_fp8e4nv'
```

The full-width Q/DQ autotune configs remain useful for other shapes and for
future investigation, but the rowwise FP8 up/gate save-Q path defaults to the
two-chunk helper because it is more robust for the current training shape.

## Interpretation

The slow full-width kernel looked like a bad Triton specialization rather than
a fundamental bandwidth limit:

- same logical op, same dtype, contiguous input
- much higher register pressure on the full-width case
- much lower occupancy on the full-width case
- standalone or narrower benchmarks can look fine while the training profile
  selects or generates a poor wide kernel

This kind of failure mode is exactly where a narrow hand-shaped helper is
preferable to relying on a large generated kernel to always land on the right
tile.

## Future Work

If larger models make each half wide again, for example `up_gate=[M, 12288]`
with halves of 6144, generalize the helper to chunk by a target column width:

```text
quantize_rows_chunked_to_mxfp8(x, chunk_cols=3072)
```

The split only needs to preserve 32-column block alignment. The natural next
default would be four chunks of 3072 columns for a 12288-wide up/gate tensor.

If the full-width problem is reopened:

- capture a minimal repro with the exact PyTorch/Triton/CUDA versions
- record selected autotune config, regs/thread, occupancy, and PTX/SASS if
  available
- test with a clean Triton cache and with the training compile context
- consider filing an upstream Triton issue if the bad specialization is stable

For now, keep the two-chunk path as the default for rowwise FP8 recompute-mode
up/gate activation saves.
