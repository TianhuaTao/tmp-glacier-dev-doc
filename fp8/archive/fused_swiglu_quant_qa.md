# Fused SwiGLU And MXFP8 Quantization QA

Status: archived QA note. Use this as historical kernel-tuning context, not as
the active rowwise FP8 implementation plan.

You’re already doing the right high-level thing: fusing SwiGLU + rowwise MXFP8 quant into one Triton kernel. For large rows * hidden, this should usually beat torch.silu + multiply + separate quantization because it avoids extra global-memory passes; Triton’s own fused-kernel examples call out fusion as the main win for bandwidth-bound row operations.  ￼

But I would not call this “done” yet. There are a few correctness and performance issues worth fixing.

Main answer

For large prefill/training-like shapes, this is probably fast enough as a first fused implementation. For one-token decode or small rows, it may not be, because the launch, sigmoid, allocation overhead, and scale work can dominate.

Your biggest optimization opportunities are, in order:

1. Do not allocate h, qdata, and scales_u8 inside the hot path if this runs per layer/token. Pass preallocated output buffers or use a workspace.
2. Avoid storing h if downstream only needs MXFP8. The h store costs about another hidden * rows * sizeof(dtype) bytes.
3. Fix/confirm the MXFP8 scale formula. Your current formula can saturate values in some blocks.
4. Autotune BLOCK_M, BLOCK_N, num_warps, num_stages.
5. Use multiply by inverse scale instead of division.
6. Fuse scale swizzling/layout conversion with quantization if the next op is block-scaled GEMM.
7. Add fast no-mask paths for common fully-divisible shapes.

Correctness issue: hidden % block_size

Right now:

scales_u8 = torch.empty((rows, hidden // block_size), ...)

This silently drops the last partial scale block when hidden % block_size != 0. MXFP8 commonly assumes 32-value 1D blocks and a last dimension divisible by 32; NVIDIA Transformer Engine documents MXFP8 as one E8M0 scale per 32 consecutive E4M3 values and lists last-dimension divisibility by 32 as an assumption.  ￼

Add this:

if block_size != 32:
    raise ValueError("MXFP8 block_size is expected to be 32 for standard MXFP8")
if hidden % block_size != 0:
    raise ValueError(
        f"hidden must be divisible by block_size={block_size}, got hidden={hidden}"
    )
if _MXFP8_SWIGLU_BLOCK_N % block_size != 0:
    raise ValueError(
        f"BLOCK_N must be divisible by block_size={block_size}, "
        f"got BLOCK_N={_MXFP8_SWIGLU_BLOCK_N}"
    )

Also add:

if up_gate.ndim != 2:
    raise ValueError(f"up_gate must be 2D [rows, 2 * hidden], got {up_gate.shape}")

Scale formula: your current one is probably not exact MXFP8

You currently do:

largest_p2 = tl.floor(tl.log2(max_abs))
scale_unbiased = largest_p2 - 8.0

This chooses the scale from the largest power-of-two exponent of amax, not from amax / 448. It can saturate for blocks where:

448 * 2^k < amax < 512 * 2^k

For example, if amax = 500, your scale becomes 1, so 500 / 1 clips to 448. The MXFP8 recipe documented by Transformer Engine computes the E8M0 exponent from amax_block / max_fp8, where max_fp8 = 448, rounding up when needed so the largest value fits without overflow.  ￼

A safer scale computation is:

scale_unbiased = tl.ceil(tl.log2(max_abs * (1.0 / F8E4M3_MAX)))
scale_unbiased = tl.maximum(scale_unbiased, -E8M0_EXP_BIAS)
scale_unbiased = tl.minimum(scale_unbiased, E8M0_EXP_BIAS)
scale_biased_u8 = (scale_unbiased + E8M0_EXP_BIAS).to(tl.uint8)
inv_dequant_scale = tl.exp2(-scale_unbiased).to(tl.float32)
q_hp = h_r * inv_dequant_scale[:, None]

This replaces:

dequant_scale = tl.exp2(scale_unbiased).to(tl.float32)
q_hp = h_r / dequant_scale[:, None]

Even if you keep your current scale policy for accuracy reasons, I’d still replace the division with multiplication by exp2(-scale_unbiased).

Biggest performance issue: storing h

For BF16/FP16 input, per output element you are roughly doing:

read up      2 bytes
read gate    2 bytes
write h      2 bytes
write qdata  1 byte
write scale  1 / 32 byte

So the logical memory traffic is about:

~7.03 bytes per hidden element

If h is not needed, removing it drops that to about:

~5.03 bytes per hidden element

That is a meaningful improvement. I would split the API:

def swiglu_mxfp8_quant(..., return_h: bool = False):
    ...

and in the kernel:

if STORE_H:
    tl.store(h_ptr + h_offsets, h, mask=h_mask)

with STORE_H: tl.constexpr.

If h is only needed for debugging or fallback, do not write it in the fast path.

Allocation overhead

This wrapper allocates three CUDA tensors every call:

h = torch.empty(...)
qdata = torch.empty(...)
scales_u8 = torch.empty(...)

For large prefill this may be tolerable. For decode or many layers, it can matter a lot. Prefer an out-buffer API:

def _swiglu_quantize_rows_to_mxfp8_triton_out(
    up_gate: torch.Tensor,
    h: Optional[torch.Tensor],
    qdata: torch.Tensor,
    scales_u8: torch.Tensor,
    *,
    block_size: int = 32,
) -> Optional[torch.Tensor]:
    ...

Then reuse workspace buffers across layers/tokens.

Autotune the tile shape

Without knowing _MXFP8_SWIGLU_BLOCK_M, _MXFP8_SWIGLU_BLOCK_N, and the target GPU, nobody can answer “fast enough” reliably.

For this kernel, I would start with these configurations:

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 2, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 2, "BLOCK_N": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 512}, num_warps=8, num_stages=1),
    ],
    key=["n_rows", "hidden"],
)
@triton.jit
def _triton_swiglu_quantize_dim0(...):
    ...

For decode, BLOCK_M=1 often wins. For prefill/training, BLOCK_M=2 or 4 may win. I would be careful with very large BLOCK_M * BLOCK_N; the kernel holds up, gate, h, masks, and q intermediates, so register pressure can climb quickly.

Triton’s num_warps controls how many GPU threads cooperate on a program instance; for example, num_warps=8 maps to 8 * 32 = 256 threads. Its docs also note that num_stages is mostly useful for software-pipelined matrix multiplication workloads, so num_stages=1 is often the right first try for this kind of elementwise/reduction kernel.  ￼

Use scale exponent extraction only after benchmarking

You can replace log2/floor/ceil with bit extraction from FP32 exponent bits. Triton supports bitcasting via tl.cast(..., bitcast=True).  ￼

But I would not do this first. You only do one scale computation per 32 values, while sigmoid is per value. Bit extraction may help, but it is unlikely to be the first bottleneck unless profiling shows SFU/math is not dominant.

Add no-mask fast paths

Right now every tile computes and uses:

h_mask = (row_idx < n_rows) & (col_idx < hidden)

For most LLM shapes, hidden is divisible by BLOCK_N, and often rows is divisible by BLOCK_M in prefill. You can add constexpr flags:

EVEN_M: tl.constexpr
EVEN_N: tl.constexpr

and then:

if EVEN_M and EVEN_N:
    up = tl.load(up_gate_ptr + up_offsets).to(tl.float32)
    gate = tl.load(up_gate_ptr + gate_offsets).to(tl.float32)
else:
    up = tl.load(up_gate_ptr + up_offsets, mask=h_mask, other=0.0).to(tl.float32)
    gate = tl.load(up_gate_ptr + gate_offsets, mask=h_mask, other=0.0).to(tl.float32)

Triton’s tl.load mask avoids loading masked-out elements and returns other for them, so your current code is correct for tails; the fast path just avoids paying the mask cost on full tiles.  ￼

Downstream GEMM scale layout may be a bigger bottleneck

Your scales are returned as:

(rows, hidden // 32)

That is the natural rowwise scale layout. But block-scaled matmul often wants scale factors in a hardware-friendly swizzled/packed layout. Triton’s block-scaled matmul tutorial describes scale factors logically as (M, K // VEC_SIZE) but notes that packed layouts are used to make scale access contiguous in the MMA loop.  ￼ Transformer Engine similarly says scale swizzling can be fused with quantization when no communication step is needed.  ￼

So if your next op is a Blackwell MXFP8 GEMM, one of the best optimizations may be: write scales directly in the layout the GEMM consumes, instead of returning row-major scales and swizzling later.

Benchmark it this way

Measure both the full wrapper and the kernel-only path. The full wrapper includes allocation and possible .contiguous() cost; the kernel-only path tells you whether the Triton kernel itself is the problem.

import torch
import triton
@torch.no_grad()
def bench_swiglu_quant(rows, hidden, dtype=torch.bfloat16, block_size=32, reps=100):
    x = torch.randn((rows, 2 * hidden), device="cuda", dtype=dtype)
    # Compile / warm up
    _swiglu_quantize_rows_to_mxfp8_triton(x, block_size=block_size)
    torch.cuda.synchronize()
    ms = triton.testing.do_bench(
        lambda: _swiglu_quantize_rows_to_mxfp8_triton(x, block_size=block_size),
        warmup=25,
        rep=reps,
    )
    elems = rows * hidden
    logical_bytes = elems * (
        2 * x.element_size()   # up + gate loads
        + x.element_size()     # h store
        + 1                    # qdata store
        + 1.0 / block_size     # scale store amortized
    )
    logical_gbps = logical_bytes / ms / 1e6
    print(
        f"rows={rows}, hidden={hidden}, dtype={dtype}, "
        f"time={ms:.4f} ms, logical BW={logical_gbps:.1f} GB/s"
    )

Also test a no-h variant with:

logical_bytes_no_h = elems * (
    2 * x.element_size()
    + 1
    + 1.0 / block_size
)

If no-h is much faster, your bottleneck is memory traffic. If it is not much faster, sigmoid, FP8 conversion, scale computation, register pressure, or launch overhead is likely dominant.

Practical recommendation

I would change the kernel in this order:

1. Add hidden % 32 and ndim checks.
2. Add out-buffer API to remove allocation overhead.
3. Make h storage optional.
4. Change q_hp = h_r / scale to q_hp = h_r * inv_scale.
5. Decide whether you want exact no-overflow MXFP8 scaling:
   scale = pow2ceil(amax / 448)
   instead of the current exponent-floor policy.
6. Autotune BLOCK_M/BLOCK_N/warps with num_stages=1.
7. If feeding MXFP8 GEMM, write scales directly in the GEMM-ready swizzled layout.

The fusion is good. The biggest likely wins are not tiny arithmetic tweaks; they are removing unnecessary writes/allocations and matching the scale layout expected by the next GEMM.

## Follow-up benchmark and current decision

I would not enable Triton autotune by default for this kernel. The warmup cost is easy to explain here: Triton autotune compiles and benchmarks every candidate for every distinct specialization key. In this training path that cost is multiplied by ranks, layers, and any distinct row counts caused by routing/padding. The kernel shape is stable enough that offline tuning plus fixed constants is a better default.

For the high-precision input path `_swiglu_quantize_rows_to_mxfp8_triton`, the best fixed config I found around the current training shape was:

```
BLOCK_M=8
BLOCK_N=256
num_warps=4
num_stages=1
```

Kernel-only timing, median ms, `hidden=4096`, bf16 input:

```
rows     old 64x64/s3    new 8x256/s1
8192     0.0608          0.0550
32768    0.1907          0.1666
65536    0.3730          0.3229
```

Wrapper timing with allocations is noisier, but the large-row case still improves:

```
rows     wrapper ms
8192     0.0668
32768    0.1798
65536    0.3361
```

The FP8-input SwiGLU variant should not share this new config. Its extra scale loads prefer the previous tile:

```
_swiglu_quantize_rows_from_mxfp8_triton:
BLOCK_M=64
BLOCK_N=64
num_warps=4
num_stages=3
```

Autotune can still be useful as an offline exploration tool or an explicit debug knob, but not as the production default.

## Comparison Against `torch.compile` SwiGLU + Standalone Q

I also compared the fused Triton SwiGLU+MXFP8-Q kernel against:

```
h = torch.compile(lambda x: up * silu(gate))(up_gate)
q, scales = quantize_to_mxfp8(h)
```

This is a useful baseline because the compiled SwiGLU kernel by itself is very fast. But it does not produce q/scales, so standalone Q has to read `h` again and launch a second kernel.

Median ms, bf16 input, `hidden=4096`:

```
rows     fused SwiGLU+Q   compiled SwiGLU only   compiled SwiGLU + Q
8192     0.0663           0.0625                 0.0888
16384    0.1041           0.0922                 0.1337
32768    0.1819           0.1575                 0.2317
65536    0.3406           0.2828                 0.4262
```

The compiled SwiGLU output matched the fused kernel's `h` exactly in this test (`max_h_err=0.0`). The fused path remains the better production path when q/scales are required.

## Plan: Avoid Saving Down-Projection Input

Current rowwise routed expert activation chain:

```text
dispatch -> x1 -> up/gate gmm -> x2 -> swiglu -> x3 -> down gmm -> x4 -> combine
```

The important saved/live tensors are:

- `x1`: dispatched expert input, needed for first grouped-mm wgrad.
- `x2`: up/gate projection output, needed for SwiGLU backward.
- `x3`: activated hidden / down-projection input, needed for second grouped-mm wgrad.
- `x4`: down-projection output / combine input, usually a persistent symmetric buffer.

The memory target is `x3`. Since `x3 = swiglu(x2)`, we can avoid saving `x3` and recompute it from saved `x2` during backward.

### BF16 Path

Forward today:

```text
x1_bf16 -> grouped_mm(w_up_gate) -> x2_bf16
x3_bf16 = swiglu(x2_bf16)
x3_bf16 -> grouped_mm(w_down) -> x4_bf16
```

Backward today keeps `x3_bf16` alive for the down-projection wgrad.

Proposed BF16 change:

1. Add a fused autograd region around `swiglu(x2) + down grouped-mm`.
2. In forward:
   - compute `x3_bf16 = swiglu(x2_bf16)`;
   - run down grouped-mm;
   - save `x2_bf16`, down weight, offsets, and any metadata needed by grouped-mm backward;
   - do not save `x3_bf16`.
3. In backward:
   - recompute `x3_bf16 = swiglu(x2_bf16)`;
   - compute down wgrad from `grad_x4` and recomputed `x3_bf16`;
   - compute `grad_x3`;
   - compute SwiGLU backward from `x2_bf16` and `grad_x3`;
   - return `grad_x2` and down-weight grad.

This should be an exact compute-for-memory trade, modulo normal kernel-ordering differences. It removes one capacity-sized BF16 hidden activation:

```text
rank_capacity * hidden * 2 bytes
```

For the current debug shape `(40960, 2048)`, that is about 160 MiB per block instance.

### FP8 Path

Forward today:

```text
x1_q, x1_scales -> up/gate grouped-mm -> x2_bf16
x3_bf16, x3_q, x3_scales = swiglu_Q(x2_bf16)
x3_q, x3_scales -> down grouped-mm -> x4_bf16
```

Backward today saves `x3_q/x3_scales` and dequantizes them for down wgrad. That is faithful to the current quantized-LHS backward approximation, but it costs memory and adds a DQ step.

Preferred FP8 change:

1. Keep forward unchanged:
   - down forward still consumes `x3_q/x3_scales`;
   - this preserves the FP8 forward path and kernel selection.
2. Do not save `x3_q/x3_scales` for down wgrad.
3. Save `x2_bf16` instead, which is already needed for SwiGLU backward.
4. In backward:
   - recompute `x3_bf16 = swiglu(x2_bf16)`;
   - use recomputed BF16 `x3_bf16` as the LHS for down wgrad;
   - compute down dgrad through the normal FP8-weight dgrad path;
   - compute SwiGLU backward from `x2_bf16` and `grad_x3`.

This intentionally changes FP8 training semantics for down wgrad:

```text
current:  wgrad_down uses DQ(x3_q)
proposed: wgrad_down uses recomputed BF16 swiglu(x2)
```

That is likely a better trade than reproducing the current exact approximation:

- less saved activation memory: no persistent `x3_q/x3_scales`;
- less backward work: no DQ of saved `x3_q`;
- better wgrad numerics: BF16 recompute instead of dequantized FP8 activation;
- forward behavior unchanged: down forward still uses FP8 activation.

The exact FP8 recompute alternative would be to rerun `swiglu_Q(x2)` in backward and then dequantize for wgrad. That mostly exists as a baseline/debug option; it is slower and has worse wgrad numerics than BF16 recompute.

### Implementation Sketch

Start with BF16 because it should be numerically equivalent:

1. Add a small custom autograd function for `swiglu + down grouped-mm`.
2. Reuse the existing grouped-mm backward helpers where possible instead of duplicating kernel math.
3. Preserve explicit output buffers, especially `down_proj_out`, because rowwise BF16 uses persistent combine buffers.
4. Keep the up/gate grouped-mm path unchanged at first; it still needs `x1` for first wgrad and `x2` for SwiGLU backward.
5. Validate saved activation accounting with instrumentation that catches both `ctx.save_for_backward` tensors and tensors held directly on custom autograd contexts.

Then add FP8:

1. Add a rowwise FP8 mode where down wgrad uses recomputed BF16 SwiGLU output.
2. Keep current saved-`h_q` behavior behind a debug/baseline flag until numerics are validated.
3. Compare:
   - saved activation memory;
   - backward time;
   - loss/grad stability over at least 10+ steps;
   - longer convergence if this becomes the production FP8 path.

### Open Questions

- Whether down dgrad should also be routed through a fused region so the recomputed `x3_bf16` has a very short lifetime.
- Whether FP8-only parameter storage wants wgrad accumulation directly into the FP8 weight store or through the existing BF16 anchor path.
- Whether activation checkpointing should use this same recompute path or whether it should remain independent.
