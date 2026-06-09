# MXFP8 Linear Attention Projections

Date: 2026-05-24

Status: Current reference / active tuning

## Scope

This note documents the dense `MXFP8Linear` path added for fused attention
projections. It is separate from the older MoE rowwise/grouped FP8 path.

Primary code:

- `OLMo-core/src/olmo_core/nn/mxfp8_linear.py`
- `OLMo-core/src/olmo_core/kernels/mxfp8_linear.py`
- `OLMo-core/src/olmo_core/nn/attention/__init__.py` (`FusedAttentionV2`)
- `OLMo-core/src/olmo_core/nn/fp8_weight.py` (`FP8WeightStore`)

Benchmark helper:

- `OLMo-core/src/scripts/train/attention_projection_bench.py`

## Purpose

`MXFP8Linear` replaces selected dense attention projection linears with
MXFP8 scaled-mm while keeping optimizer-owned logical weights. The target use
case is `FusedAttentionV2` QKV and output projections.

The module does not keep a full resident bf16 trainable parameter for optimizer
updates. The `weight` tensor is only an initialization/checkpoint/cache anchor.
The actual trainable logical weight is exposed through `named_fp8_weight_stores()`
as an `FP8WeightStore`, so the fused optimizer can own the fp32 main weight and
refresh MXFP8 caches from that main weight.

## Weight Store Layout

For a logical linear weight:

```text
weight: [out_features, in_features]
```

the store owns two MXFP8 RHS cache orientations:

```text
rhs            = weight.T  # [in_features, out_features], used by forward
rhs_for_dgrad  = weight    # [out_features, in_features], used by dgrad
```

Both are stored as:

```text
qdata:  float8_e4m3fn
scale:  float8_e8m0fnu in cuBLAS blocked/swizzled layout
shape:  original dense RHS shape
```

`prequantize_scaled_mm_rhs(mat_b)` quantizes a dense RHS `[K, N]` by first
viewing it as rows of `[N, K]`, then transposing qdata back to `[K, N]`. This
matches the RHS layout expected by PyTorch `F.scaled_mm` / `torch._scaled_mm`.

## Forward Math

Dense linear math is:

```text
out = x @ weight.T
```

with shapes:

```text
x:        [M, in_features]
weight:   [out_features, in_features]
weight.T: [in_features, out_features]
out:      [M, out_features]
```

The MXFP8 implementation uses:

```text
out = scaled_mm(MXFP8(x), cached_MXFP8(weight.T))
```

The output dtype is bf16.

Current constraints:

- Input activation must be CUDA bf16.
- `in_features` must be divisible by 32.
- `out_features` must be divisible by 32 for training.
- Flattened training batch dimension `M` must be divisible by 32 for wgrad.

The code intentionally does not pass `use_fast_accum`. PyTorch's default is
used. In the local PyTorch build, `use_fast_accum` is documented as Hopper-only,
and the target machine is Blackwell B200.

## Backward Math

For:

```text
out = lhs @ rhs
```

where:

```text
lhs:      [M, K]
rhs:      [K, N]
out:      [M, N]
grad_out: [M, N]
```

the gradients are:

```text
grad_lhs = grad_out @ rhs.T
grad_rhs = lhs.T @ grad_out
```

For linear:

```text
out = x @ weight.T
```

the gradients are:

```text
grad_x      = grad_out @ weight
grad_weight = grad_out.T @ x
```

`MXFP8Linear` computes both dgrad and wgrad with MXFP8 scaled-mm:

```text
grad_x      = scaled_mm(MXFP8(grad_out), cached_MXFP8(weight))
grad_weight = scaled_mm(MXFP8(grad_out.T), saved_MXFP8_RHS(x))
```

The resulting `grad_weight` is bf16 and is accumulated into the
`FP8WeightStore`, not returned as a tensor gradient for `weight`.

## Why Save Activation As RHS

Forward already quantizes `x` as the LHS. However, wgrad needs `x` as the RHS of:

```text
grad_out.T @ x
```

The LHS and RHS scale layouts are not interchangeable. Reusing the forward
LHS q/scales as RHS q/scales gives incorrect numerics because the RHS path
requires qdata and scales produced by quantizing `x.T` rowwise, then exposing
qdata back in `[M, K]` RHS shape.

Therefore forward saves an additional prequantized RHS view of `x` when wgrad is
needed:

```text
saved_MXFP8_RHS(x) = prequantize_scaled_mm_rhs(x)
```

A useful way to think about the layout relationship is:

```text
Q_LHS(t) == Q_RHS(t.T)
Q_RHS(t) == Q_LHS(t.T)
```

up to how qdata is exposed to `scaled_mm`. This identity does not let wgrad reuse
the forward `Q_LHS(x)`, because wgrad needs `Q_RHS(x)`, which is equivalent to
rowwise quantization of `x.T`.

Similarly, dgrad needs `Q_LHS(grad_out)`, while wgrad needs
`Q_LHS(grad_out.T)`, which is equivalent to `Q_RHS(grad_out)`. Rewriting wgrad
as:

```text
grad_weight_t = x.T @ grad_out
```

would move the `grad_out.T` quantization into RHS prequantization of `grad_out`;
it would not remove the quantization work. It would also produce a transposed
gradient relative to the current `FP8WeightStore` contract, which expects
`grad_weight` in logical weight shape `[out_features, in_features]`.

The activation quantization requirements for full MXFP8 training are therefore:

```text
x as LHS:                         forward
x as RHS / x.T rowwise:           wgrad
grad_out as LHS:                  dgrad
grad_out.T as LHS / grad_out RHS: wgrad
```

`MXFP8Linear` can also save the bf16 input instead:

```text
save_wgrad_input="mxfp8": save prequantize_scaled_mm_rhs(x) in forward
save_wgrad_input="bf16":  save x in forward and prequantize it as RHS in backward
```

Both modes let wgrad use full MXFP8 math. The difference is not the GEMM math;
it is where the activation RHS quantization runs and what storage is kept alive
between forward and backward. Backward still quantizes `grad_out.T` in both
modes because that tensor is only known during backward.

## Attention Activation Memory Accounting

The saved RHS activation is not always a net memory saving at the whole-attention
level. It depends on whether another backward function already keeps the same
bf16 activation storage alive.

For QKV projection:

```text
qkv = w_qkv(x)
```

the bf16 `Linear` path saves `x` for QKV wgrad. The MXFP8 path instead keeps
`prequantize_scaled_mm_rhs(x)`. Within the attention module, this replaces a
bf16 saved activation with an MXFP8 RHS activation:

```text
bf16 x:     2.00000 bytes / element
MXFP8 RHS:  1.03125 bytes / element
```

For output projection:

```text
att = flash_attention(q, k, v)
y = w_out(att)
```

Flash attention backward saves the bf16 attention output `att` (often called
`O`) together with metadata such as LSE. In the bf16 `Linear` path, `w_out`
also saves its input, but that input aliases the same `att` storage; it is an
extra autograd reference, not another bf16 allocation.

In the MXFP8 `w_out` path, flash attention still keeps bf16 `att`. If
`w_out` also saves `prequantize_scaled_mm_rhs(att)` in forward, it adds an
MXFP8 RHS copy on top of the bf16 flash-attention output:

```text
bf16 flash-attention output: 2.00000 bytes / element
additional MXFP8 RHS(att):  1.03125 bytes / element
```

For this reason `FusedAttentionV2` uses different save policies for the two
attention projections:

```text
w_qkv: save_wgrad_input="mxfp8"
w_out: save_wgrad_input="bf16"
```

`w_out` still uses MXFP8 GEMMs for forward, dgrad, and wgrad, but it does not
keep an extra FP8 copy of `att` across the forward/backward boundary. Its RHS
quantization is moved into backward instead. This should improve activation
memory for the output projection case, with similar total fwd+bwd compute.

## QKV Double Quantization Profile Note

When `w_qkv` uses `save_wgrad_input="mxfp8"`, the forward has two activation
quantizations:

```text
1. forward LHS Q:       quantize_rows_to_mxfp8(x)
2. saved RHS input Q:   prequantize_scaled_mm_rhs(x)
```

For an activation shaped `[4096, 16384]`, those appear as different Triton
kernel shapes:

```text
forward LHS Q:      [4096, 16384]  contiguous row-major input
saved RHS input Q:  [16384, 4096]  x.T strided input
```

The second path is slower even though the element count is the same. It
quantizes rows of `x.T` because RHS MXFP8 scales are defined over the reduction
dimension of the RHS operand. With original contiguous `x` strides
`(16384, 1)`, the transposed view has strides `(1, 16384)`, so columns within a
Triton row are strided through memory. Profiles also show a different autotuned
tile with higher register pressure and lower occupancy.

A standalone check for this shape showed the same direction:

```text
q rows x contiguous      0.037 ms
q rows x.T strided       0.097 ms
q halves x.T strided     0.103 ms
q rows x.T contiguous    0.038 ms
```

So this is related to the two-chunk MXFP8 note as a Triton specialization
problem, but the main issue here is the strided transpose read. Splitting the
transposed view into halves does not address that memory pattern. The likely
useful optimization is a dedicated RHS prequantizer that reads original
row-major `x` coalesced and directly produces the RHS q/scales layout needed by
`scaled_mm`, instead of implementing RHS prequantization as rowwise
quantization of `x.T`.

An initial column-wise RHS prequantizer that reads row-major `x` directly was
byte-equivalent to the `x.T` rowwise path, but did not beat it as a standalone
kernel:

```text
shape [4096, 16384]
old rowwise x.T        0.0967 ms
new columnwise x       0.1002 ms

shape [16384, 5120]
old rowwise x.T        0.1192 ms
new columnwise x       0.1232 ms
```

The reason is that it fixes the strided loads but introduces less friendly
scale/q layout stores. The next better target is to fuse quantization with scale
swizzling:

```text
current:
  quantize_rows_to_mxfp8(...) -> q + unblocked scales
  to_blocked(scales)          -> blocked e8m0 scales for scaled_mm

desired:
  quantize_*_to_mxfp8_blocked(...) -> q + blocked e8m0 scales
```

That would remove the separate scale-layout copy for all dense attention MXFP8
GEMMs:

- QKV forward LHS quantization
- QKV saved-input RHS quantization
- output-projection forward LHS quantization
- output-projection backward-time RHS quantization when `save_wgrad_input="bf16"`

The existing grouped MoE helper already has a fused quantize+blocked-scale
kernel for grouped rows. A dense attention version should use the same blocked
scale address math without grouped offsets, and a separate column-wise/RHS
variant should write blocked scales for `[K, M//32]` directly.

In a later profile, dense scale swizzling was not the dominant cost because
`torch.compile` lowered it into a fast fused pointwise/view/clone kernel. The
larger immediate issue was the generic row quantizer selecting weak tile shapes
inside the training profile, for example:

```text
[4096, 16384]  grid rows/8,  cols/256   ~105 us
[16384, 5120]  grid rows/64, cols/128   ~177 us
```

Standalone timing consistently preferred a much wider tile for the attention
and routed-MoE shapes:

```text
BLOCK_M=8, BLOCK_N=1024, num_warps=4, num_stages=1
```

As a diagnostic, pinning the row quantizer to that config put standalone row-Q
timings in the expected range:

```text
[4096, 16384]   ~0.045 ms
[16384, 4096]   ~0.041 ms
[16384, 5120]   ~0.045 ms
[81920, 3072]   ~0.124 ms
```

However, a global pin is not a good long-term policy while model shapes are
changing frequently. The active code keeps the broad autotune list. The next
thing to investigate is why the autotuner sometimes selects weak configs in the
compiled training profile, ideally by improving the autotune key/policy or by
splitting out a dense-attention-specific quantizer rather than constraining all
rowwise MXFP8 users.

## Triton Cache Race

Triton autotune compiles several kernel/config variants. In multi-rank training,
letting all local ranks share the default `/root/.triton/cache` can produce
intermittent failures like:

```text
FileNotFoundError: ... /root/.triton/cache/.../_triton_mxfp8_quantize_dim0.cubin
```

The failure is not a numerical or shape problem. It is a compiler-cache race:
one process sees a cache entry while another process is still writing,
replacing, or invalidating files for the same hash. Restarting can make one
missing cubin disappear and another appear because the race moves to a different
autotuned variant.

The default is now to use a per-local-rank Triton cache directory unless the
launcher explicitly sets `TRITON_CACHE_DIR`:

```text
/tmp/olmo-triton-cache/{job_id}/{host}/local_rank_{LOCAL_RANK}
```

Overrides:

```text
TRITON_CACHE_DIR=/some/path        # explicit cache path
OLMO_TRITON_CACHE_BASE=/tmp/path   # change generated base dir
OLMO_DISABLE_PER_RANK_TRITON_CACHE=1
```

## Autograd Contract

The custom autograd function takes:

```text
mat_a
prequantized_rhs
prequantized_rhs_for_dgrad
wgrad_sink
save_wgrad_input_as_mxfp8
```

Forward:

1. Assert bf16 activation input.
2. Validate that `rhs_for_dgrad` is the transpose-orientation counterpart of
   `rhs`.
3. If `wgrad_sink` is present and `save_wgrad_input_as_mxfp8=True`,
   prequantize `mat_a` as an RHS and store it on the context.
4. If `wgrad_sink` is present and `save_wgrad_input_as_mxfp8=False`, save the
   bf16 `mat_a` and defer RHS prequantization to backward.
5. Run MXFP8 scaled-mm for `mat_a @ rhs`.

Backward:

1. Assert bf16 output gradient.
2. Compute dgrad with `grad_out @ weight` using cached `rhs_for_dgrad`.
3. Compute wgrad with `grad_out.T @ mat_a` using either saved RHS-prequantized
   `mat_a` or a backward-time RHS prequantization of the saved bf16 `mat_a`.
4. Accumulate wgrad into `wgrad_sink`.
5. Return no gradient for the FP8 caches or sink object.

## Why Not A Float8 Parameter

Using a raw `nn.Parameter` with an FP8 dtype is the wrong abstraction:

- PyTorch would try to accumulate `.grad` in the parameter dtype.
- The useful model representation is qdata plus scale tensors, not one FP8
  tensor.
- Forward and dgrad require two different RHS orientations.
- The optimizer should update an fp32 logical main weight, then refresh MXFP8
  caches.

`FP8WeightStore` is the logical boundary: it exposes the weight to optimizer and
checkpoint code while the module consumes MXFP8 physical caches.

## FusedAttentionV2 Usage

`FusedAttentionV2` can build QKV and output projections as `MXFP8Linear` when
their MXFP8 flags are enabled. The legacy `mxfp8_projections=True` flag remains
as shorthand for enabling both projections, but the preferred knobs are split:

Typical training config wiring:

```python
AttentionConfig(
    name=AttentionType.fused_v2,
    mxfp8_qkv_projection=USE_FP8,
    mxfp8_out_projection=False,
)
```

This lets the current training setup use MXFP8 for the packed QKV projection
while keeping the output projection in bf16. That matches the activation-memory
accounting above: QKV can replace a unique bf16 saved input, while `w_out`'s
input is already kept alive by FlashAttention backward.

`MoEFusedV2Transformer.named_fp8_weight_stores()` must expose attention stores
in addition to block/expert stores so the optimizer sees them.

## Benchmark Notes

Use:

```bash
PYTHONPATH=/workspace/OLMo-core/src \
python /workspace/OLMo-core/src/scripts/train/attention_projection_bench.py \
  --backend flash_4 \
  --batch-size 2 \
  --seq-len 8192 \
  --d-model 4096 \
  --d-attn 5120 \
  --n-heads 40 \
  --n-kv-heads 10 \
  --warmup 5 \
  --iters 20 \
  --cases fused_v2_bf16 fused_v2_mxfp8
```

Representative result after full MXFP8 backward and mixed saved-input policy
(`w_qkv="mxfp8"`, `w_out="bf16"`):

```text
          case   fwd fwd+bwd qkv_f core_f out_f qkv_b core_b out_b bwd_parts
 fused_v2_bf16 1.978   7.718 0.654  1.075 0.445 1.846  3.964 1.217     7.027
fused_v2_mxfp8 1.682   7.713 0.455  1.025 0.354 1.549  3.859 1.421     6.830
```

Larger projection result with `batch=1`, `seq_len=8192`, `d_model=8192`,
`d_attn=10240`, `n_heads=80`, `n_kv_heads=10`, `warmup=3`, `iters=10`:

```text
          case   fwd fwd+bwd qkv_f core_f out_f qkv_b core_b out_b bwd_parts
 fused_v2_bf16 2.767   9.843 1.047  1.109 0.829 2.590  4.325 2.134     9.049
fused_v2_mxfp8 2.163   8.459 0.697  1.054 0.580 2.029  4.250 1.792     8.071
```

Nsight Systems captures should use the benchmark's explicit profiler range:

```bash
nsys profile \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --trace=cuda,nvtx,cublas \
  --sample=none \
  --cpuctxsw=none \
  --output=nsys_reports/attention_fused_v2_mxfp8_steady \
  python /workspace/OLMo-core/src/scripts/train/attention_projection_bench.py \
    --backend flash_4 \
    --batch-size 2 \
    --seq-len 8192 \
    --d-model 4096 \
    --d-attn 5120 \
    --n-heads 40 \
    --n-kv-heads 10 \
    --warmup 2 \
    --iters 20 \
    --cases fused_v2_mxfp8 \
    --cuda-profiler-range
```

The benchmark prewarms before `cudaProfilerStart()` so Triton/CUTLASS compile
and autotune noise is outside the captured range.

## Open Tuning Questions

- Forward now pays the activation RHS prequantization cost when wgrad is needed.
  This is intentional, but end-to-end should be watched for smaller `M` where
  the extra forward quantization may dominate.
- `grad_out.T` quantization remains in backward. A fused transpose+quantize path
  could reduce overhead if this becomes a bottleneck.
- The output projection backward remains close to bf16 in some runs; use NVTX
  ranges in the benchmark to compare `out_bwd` specifically.
- The current path is CUDA/B200 focused. Recheck PyTorch `scaled_mm` semantics
  before changing device assumptions or reintroducing architecture-specific
  options.
