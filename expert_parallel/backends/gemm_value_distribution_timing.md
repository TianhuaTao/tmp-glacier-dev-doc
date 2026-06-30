# GEMM Value Distribution Timing Pitfall

Date: 2026-06-25

## Scope

This note records a benchmark pitfall found while comparing OLMo rowwise EP and
DeepEP V2: BF16 GEMM timing changed substantially when only the numeric values
inside the weight tensor changed. The effect appeared in the full routed expert
MLP, then reproduced in a minimal PyTorch-only script with a single grouped GEMM
and a single dense GEMM.

The practical takeaway:

```text
Do not benchmark expert GEMMs with torch.empty() or otherwise mismatched expert
weight distributions. Initialize or load realistic weights on every path before
comparing backends.
```

## Why This Became Important

An earlier same-routing rowwise-vs-DeepEP V2 benchmark appeared to show DeepEP
V2 expert GEMMs running slower than rowwise. We later found the comparison was
contaminated:

- DeepEP standalone expert weights were initialized with normal random BF16
  values.
- Rowwise local expert weights after `apply_ep(...)` were left in a
  `torch.empty()` state.

Those are not the same GEMM operands. After forcing rowwise local expert weights
to normal random values, the old rowwise advantage disappeared.

Corrected no-wave large benchmark:

```text
8x B300 single node
tokens/rank=16384
d_model=8192
hidden_size=8192
num_experts=64
top_k=8
bf16
compile=expert modules
shared_expert=false
balanced_routing=deepep

forward:
  rowwise:    56.411 ms
  deepep_v2:  55.116 ms

backward:
  rowwise:   104.717 ms
  deepep_v2:  96.834 ms

forward_backward:
  rowwise:   166.360 ms
  deepep_v2: 162.546 ms
```

Detailed DeepEP investigation:

```text
/workspace/dev_notes/expert_parallel/backends/archive/deepep_v2_same_routing_expert_gemm_slowdown_report.md
```

## Minimal Reproducer

Script:

```text
/workspace/OLMo-core/src/scripts/train/routed_experts_weight_init_probe.py
```

The final version intentionally avoids OLMo, DeepEP, NVSHMEM, routing, the full
`RoutedExperts` module, activation, and the second expert GEMM. It measures:

```python
torch.nn.functional.grouped_mm(x, weight, offs=offs)
torch.mm(x, weight)
```

Command:

```bash
cd /workspace/OLMo-core
python src/scripts/train/routed_experts_weight_init_probe.py \
  --d-model 8192 \
  --hidden-size 8192 \
  --local-experts 8 \
  --rows-per-expert 16384 \
  --warmup 2 \
  --iters 5 \
  --init-modes empty normal uniform rand_sign zero fill \
  --ops grouped_mm mm
```

Single-rank results:

```text
grouped_mm empty:     30.213 ms
grouped_mm normal:    31.059 ms
grouped_mm uniform:   31.682 ms
grouped_mm rand_sign: 25.979 ms
grouped_mm zero:      18.896 ms
grouped_mm fill:      20.606 ms

mm empty:             24.321 ms
mm normal:            24.724 ms
mm uniform:           25.829 ms
mm rand_sign:         24.160 ms
mm zero:              19.424 ms
mm fill:              24.350 ms
```

Relative to the faster mode:

```text
grouped_mm normal vs rand_sign: normal is ~19.6% slower
grouped_mm normal vs zero:      normal is ~64.4% slower
mm normal vs zero:              normal is ~27.3% slower
```

These gaps are larger than the original suspected DeepEP GEMM slowdown, so
operand value distribution alone was large enough to explain the earlier
observation.

## What We Think Is Happening

This does not mean PyTorch or CUTLASS is semantically skipping GEMM work for
zero or constant weights. The public grouped-MM call surface has shapes,
offsets, layout, dtype, and groups; it has no "all zero" semantic flag. A
full-matrix value scan would also be too expensive for normal GEMM dispatch.

The current best explanation is hardware/runtime data dependence:

1. **Power and clock behavior.** Tensor Core kernels execute the same broad
   instruction stream, but electrical switching depends on operand bits,
   accumulator values, register-file traffic, L2 traffic, and store data. High
   entropy BF16 random values produce more switching than zero, constant, or
   low-entropy values. A power-governed GPU can then sustain different clocks
   or avoid power-limit throttling for lower-switching inputs.

2. **Memory compression / low-entropy traffic.** Zero and constant tensors are
   highly compressible. On GPUs with inline compression, low-entropy global
   memory traffic can have higher effective bandwidth and lower memory-system
   pressure. This is likely more visible for grouped GEMM than for one large
   dense GEMM because grouped GEMM is less ideal and more exposed to metadata,
   grouping, output, and memory effects.

3. **BF16 bit patterns matter.** `rand_sign` is numerically random-looking but
   has fixed magnitude/exponent bits and random sign bits only. It lands between
   continuous random and constant weights, which supports a bit-level entropy
   explanation rather than a pure numerical distribution explanation.

4. **`torch.empty()` is not a meaningful model-weight benchmark.** Empty tensors
   contain uninitialized/stale data. For BF16 that can include zeros, finite
   values, subnormals, infinities, NaNs, or allocator-reused low-entropy
   patterns. Treat `empty` results as a diagnostic, not a backend performance
   result.

5. **Special values may be secondary.** NaN/Inf/subnormal handling could affect
   some `empty` cases, but normal, uniform, rand-sign, zero, and fill are enough
   to show the broader value-dependent timing effect without relying on invalid
   values.

## Why grouped_mm And mm Differ

The minimal results show both grouped and dense GEMM are value-dependent, but
not in exactly the same way:

```text
grouped_mm:
  zero and fill are both much faster than normal/uniform.

mm:
  zero is much faster, but fill is close to normal speed.
```

This suggests the effect is not a simple "dense GEMM skips constant weights"
optimization. Grouped GEMM likely exposes more memory/layout/compression or
grouping sensitivity than a single dense GEMM. Dense `mm` still shows a strong
zero effect, consistent with lower switching and/or compressible zero data, but
constant fill does not get the same benefit there.

## Backend Benchmark Rules Going Forward

For rowwise/DeepEP/HybridEP/IBGDA/TMA backend comparisons:

1. Initialize or load every expert parameter on every path.
2. Never compare a normal-initialized path against a `torch.empty()` path.
3. Use the same routing and the same valid token counts when isolating backend
   transport.
4. If comparing GEMM timings specifically, log the expert weight value
   distribution on every rank.
5. Keep one minimal PyTorch-only GEMM probe around as a sanity check when a
   backend appears to affect GEMM kernels.

The benchmark harness now defaults model-backed local expert weights to normal
initialization after `apply_ep(...)`:

```text
/workspace/OLMo-core/src/scripts/train/wave_ep_moe_bench.py
--model-local-expert-weight-init normal
```

Use `--model-local-expert-weight-init empty` or `source_default` only for
diagnostics.

## Useful Debug Checks

Before blaming a communication backend for GEMM speed, dump lightweight tensor
statistics around the expert GEMM inputs and weights:

```python
def tensor_stats(t, name):
    x = t.detach()
    xf = x.float()
    finite = torch.isfinite(xf)
    print(
        name,
        "shape", tuple(x.shape),
        "dtype", x.dtype,
        "ptr", hex(x.data_ptr()),
        "finite_all", bool(finite.all().item()),
        "nan", int(torch.isnan(xf).sum().item()),
        "inf", int(torch.isinf(xf).sum().item()),
        "zero_frac", float((x == 0).float().mean().item()),
        "mean", float(xf[finite].mean().item()) if finite.any() else float("nan"),
        "std", float(xf[finite].std().item()) if finite.any() else float("nan"),
        "min", float(xf[finite].min().item()) if finite.any() else float("nan"),
        "max", float(xf[finite].max().item()) if finite.any() else float("nan"),
    )

def bf16_bit_stats(t, name):
    assert t.dtype is torch.bfloat16
    bits = t.detach().view(torch.uint16)
    exp = (bits >> 7) & 0xFF
    mant = bits & 0x7F
    print(
        name,
        "exp_all_zero", int((exp == 0).sum().item()),
        "exp_all_ones", int((exp == 255).sum().item()),
        "mant_zero", int((mant == 0).sum().item()),
    )
```

For an even cleaner diagnosis, sample power and clocks while sweeping init
modes:

```bash
nvidia-smi \
  --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv \
  --loop-ms=50
```

Nsight Compute follow-up, if needed:

```text
Compare normal vs zero vs fill for:
- kernel symbol
- SM clock
- power
- tensor pipe utilization
- DRAM/L2 bytes
- compression-related memory metrics, if available
- achieved occupancy and eligible warps
```

## Status

Current conclusion:

```text
The original DeepEP GEMM slowdown suspicion should be considered contaminated.
The strongest known cause is mismatched expert weight value distributions,
especially rowwise benchmarking uninitialized local expert weights after
apply_ep(...). DeepEP V2 is not currently implicated as directly slowing the
expert GEMMs in the corrected no-wave same-routing benchmark.
```

Remaining open question:

```text
The exact hardware split between power/clock behavior and memory compression is
not yet measured. The next proof step is Nsight Compute plus SM clock/power
sampling on the minimal script.
```
