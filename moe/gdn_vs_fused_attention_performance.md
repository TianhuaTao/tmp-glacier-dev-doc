# GDN vs FusedAttentionV2 Performance Problem

Date: 2026-07-03

Status: current assessment / benchmark result.

## Summary

Standalone `GatedDeltaNet` is much slower than standalone
`FusedAttentionV2` on the Blackwell B300 system for the s004-like hybrid MoE
shape tested here. The slowdown is large enough that the current GDN hybrid is
not throughput-competitive with the regular full-attention MoE counterpart at
8k context.

This is a sequence-mixer problem, not an expert-parallel problem. The benchmark
does not include router, shared experts, routed experts, EP communication, or
pipeline parallelism.

## Benchmark Shape

The benchmark matched `OLMoE3-dev-260614-s004.py` except `d_model=2048`.

```text
d_model:        2048
d_attn:         2048
n_heads:        16
n_kv_heads:     8
head_dim:       128
expand_v:       2.0
gdn_n_v_heads:  16
gdn_head_v_dim: 256
gdn_key_dim:    2048
gdn_value_dim:  4096

batch_size:     3
seq_len:        8192
param_dtype:    float32
compute:        bf16 autocast
compile:        true

mode:           fwd-bwd
warmup_iters:   3
bench_iters:    5 timed iterations
nsys iters:     5 extra captured iterations after warmup and timing
```

Benchmark script:

```text
OLMo-core/src/scripts/train/benchmark/gdn_vs_fused_attn_bench.py
```

The nsys capture uses `cudaProfilerStart/Stop`, so the report captures five
extra steady-state iterations after compile, warmup, and the timed benchmark
iterations. The captured profile iterations are separate from the timed samples
reported below.

## Results

Timing below excludes the tiny setup bucket. In the benchmark script,
`mean_ms`/`combined_ms` includes setup such as `zero_grad(set_to_none=True)` and
constructing the grad-enabled input wrapper. For mixer compute comparisons, use
`forward + backward`.

| Mixer | Forward | Backward | Forward + backward |
| --- | ---: | ---: | ---: |
| `GatedDeltaNet` | 5.395 ms | 6.335 ms | 11.730 ms |
| `FusedAttentionV2` | 1.844 ms | 3.329 ms | 5.173 ms |

Relative slowdown:

```text
GDN forward:            2.93x slower
GDN backward:           1.90x slower
GDN forward+backward:   2.27x slower
```

The benchmark-reported totals including setup were:

```text
GDN total:       11.834 ms, setup 0.104 ms
Attention total:  5.285 ms, setup 0.113 ms
```

## Nsight Systems Reports

Capture-5 reports:

```text
/workspace/OLMo-core/profile_traces/nsys_gdn_vs_attn_s004_d2048_compile_fwd_bwd_capture5/gdn_rank00_fwd_bwd_b3_s8192_d2048_compile_capture5.nsys-rep
/workspace/OLMo-core/profile_traces/nsys_gdn_vs_attn_s004_d2048_compile_fwd_bwd_capture5/attn_rank00_fwd_bwd_b3_s8192_d2048_compile_capture5.nsys-rep
```

The traces include NVTX ranges:

```text
gdn.forward
gdn.backward
attn.forward
attn.backward
```

## Why GDN Is Expensive Here

With this shape and `expand_v=2.0`, GDN has a very wide value path:

```text
head_v_dim = head_dim * expand_v = 128 * 2 = 256
value_dim  = n_v_heads * head_v_dim = 16 * 256 = 4096
```

The GDN mixer performs:

```text
w_q   2048 -> 2048
w_k   2048 -> 2048
w_v   2048 -> 4096
w_g   2048 -> 4096
w_out 4096 -> 2048
3 causal convs
chunk gated delta rule kernels
FusedRMSNormGated
```

By contrast, the tested full-attention mixer uses:

```text
FusedAttentionV2 packed QKV
FA4 SDPA
elementwise attention gate
output projection
```

So the gap is not only the recurrent kernel. GDN has more projection work, more
non-GEMM kernels, and more memory/reduction-heavy work.

## Blackwell / FLA Assessment

The installed FLA package is:

```text
flash-linear-attention 0.4.1
```

The attention path is riding Blackwell-specialized FA4/CUTLASS kernels. The
nsys summaries show names such as:

```text
FlashAttentionForwardSm100
FlashAttentionBackwardSm100
nvjet_sm103_...
```

The GDN path is mostly generic Triton/FLA kernels, for example:

```text
layer_norm_gated_fwd_kernel
chunk_gated_delta_rule_fwd_kernel_h_blockdim64
causal_conv1d_fwd_kernel
causal_conv1d_bwd_kernel
```

This makes it plausible that FLA is not Blackwell-optimized in the same way FA4
is. However, the slowdown should not be attributed only to Blackwell support.
The current GDN config is structurally expensive at this shape, especially with
`expand_v=2.0`.

## Interpretation

For the current 8k-context s004-like shape, GDN is not a cheap replacement for
full attention on B300. The current implementation/config is unlikely to be a
fair throughput competitor to FA4 full attention unless one of these changes:

- much longer contexts make quadratic attention cost dominate,
- FLA/GDN kernels get substantially better Blackwell specialization,
- the GDN architecture is made narrower, for example smaller `expand_v` or fewer
  value heads,
- the model uses fewer GDN layers and more full-attention layers.

`expand_v=1.0` helps, but earlier standalone tests showed it was only a
mitigation, not enough to make GDN competitive with fused attention at this
shape.

## Repro Commands

GDN nsys profile:

```bash
env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/OLMo-core/src \
nsys profile \
  --force-overwrite=true \
  --output=/workspace/OLMo-core/profile_traces/nsys_gdn_vs_attn_s004_d2048_compile_fwd_bwd_capture5/gdn_rank00_fwd_bwd_b3_s8192_d2048_compile_capture5 \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --sample=none \
  --cpuctxsw=none \
  python -m scripts.train.benchmark.gdn_vs_fused_attn_bench \
    --modules gdn \
    --mode fwd-bwd \
    --batch-size 3 \
    --seq-len 8192 \
    --d-model 2048 \
    --d-attn 2048 \
    --n-heads 16 \
    --n-kv-heads 8 \
    --head-dim 128 \
    --expand-v 2.0 \
    --warmup-iters 3 \
    --bench-iters 5 \
    --compile \
    --cuda-profiler-range \
    --profile-iters 5
```

Attention nsys profile:

```bash
env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/OLMo-core/src \
nsys profile \
  --force-overwrite=true \
  --output=/workspace/OLMo-core/profile_traces/nsys_gdn_vs_attn_s004_d2048_compile_fwd_bwd_capture5/attn_rank00_fwd_bwd_b3_s8192_d2048_compile_capture5 \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --sample=none \
  --cpuctxsw=none \
  python -m scripts.train.benchmark.gdn_vs_fused_attn_bench \
    --modules attn \
    --mode fwd-bwd \
    --batch-size 3 \
    --seq-len 8192 \
    --d-model 2048 \
    --d-attn 2048 \
    --n-heads 16 \
    --n-kv-heads 8 \
    --head-dim 128 \
    --expand-v 2.0 \
    --warmup-iters 3 \
    --bench-iters 5 \
    --compile \
    --cuda-profiler-range \
    --profile-iters 5
```
