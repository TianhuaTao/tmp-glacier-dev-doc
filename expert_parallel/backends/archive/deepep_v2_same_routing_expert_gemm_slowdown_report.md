# DeepEP V2 Same-Routing Expert GEMM Slowdown

Date: 2026-06-25

Status: Archived investigation.

This report captures the original DeepEP V2 GEMM slowdown suspicion and the
investigation trail that followed. The headline suspicion is now considered
contaminated by mismatched expert weight initialization: rowwise was timing
`torch.empty()` local expert weights after `apply_ep(...)`, while DeepEP
standalone used normal-initialized expert weights. Keep this file as historical
context only.

Current replacement topic:

```text
/workspace/dev_notes/expert_parallel/backends/gemm_value_distribution_timing.md
```

Current conclusion:

```text
BF16 grouped GEMM and dense GEMM timing can depend strongly on operand value
distribution. Backend comparisons must initialize or load realistic expert
weights on every path before comparing GEMM or end-to-end timings.
```

## Summary

We are comparing two expert-parallel MoE implementations on a single 8-GPU
NVLink node:

- OLMo rowwise EP: OLMo-owned NVSHMEM rowwise dispatch/combine plus OLMo
  `RoutedExperts`.
- DeepEP V2: DeepEP `ElasticBuffer.dispatch/combine` plus the same OLMo
  `RoutedExperts` module for expert MLP compute.

After forcing both paths to use the same deterministic global top-k routing
formula, DeepEP V2 is still substantially slower end to end:

```text
rowwise same routing:   110.576 ms/iter
deepep_v2 same routing: 158.838 ms/iter
```

The slowdown is not only communication. The forward expert GEMM kernels are
also slower in the DeepEP path. The first measured iteration already shows a
gap:

```text
rowwise forward Linear1 grouped GEMM median/max: 20.831 / 21.493 ms
deepep forward Linear1 grouped GEMM median/max: 23.506 / 24.145 ms

rowwise forward Linear2 grouped GEMM median/max:  9.580 / 10.519 ms
deepep forward Linear2 grouped GEMM median/max:  11.774 / 12.163 ms
```

The gap is larger in steady measured iterations. DeepEP iteration 0 is faster
than later DeepEP iterations for reasons we have not yet explained:

```text
rowwise steady forward Linear1 grouped GEMM median/max: 21.004 / 21.765 ms
deepep steady forward Linear1 grouped GEMM median/max: 29.850 / 36.214 ms

rowwise steady forward Linear2 grouped GEMM median/max:  9.876 / 10.490 ms
deepep steady forward Linear2 grouped GEMM median/max: 13.769 / 18.155 ms
```

The open question for an expert is:

```text
Why does the same OLMo grouped expert MLP, with the same valid row count and
same deterministic routing pattern, run slower when its input comes from
DeepEP V2 dispatch?
```

## Benchmark Configuration

Single-node NVLink run:

```text
GPUs/ranks:          8
EP size:             8
tokens/rank:         16,384
d_model:             8,192
hidden_size:         8,192
total experts:       64
local experts/rank:  8
top_k:               8
dtype:               BF16
expert compile:      torch.compile on RoutedExperts.forward
shared expert:       disabled
warmup iterations:   3
measured iterations: 5
pass type:           forward + backward
```

Path-specific settings:

```text
rowwise:
  rowwise_nblocks=256
  balanced_routing=deepep

deepep_v2:
  EP_REUSE_NCCL_COMM=0
  num_sms=32
  num_qps=129
  expert_alignment=1
  async=False
  do_cpu_sync=True
  balanced_routing=deepep
```

## Profile Files

Same-routing profiles:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-073201.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-073310.nsys-rep
```

Exported SQLite files:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-073201.sqlite
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-073310.sqlite
```

Task log with the same milestone:

```text
/workspace/tasks/june24/add_deepep_v2_wave_ep.AGENTS.md
```

## Commands

Rowwise same-routing profile:

```bash
cd /workspace/OLMo-core

nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  --output=/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-073201 \
  env PYTHONPATH=src:/workspace/ref/DeepEP EP_REUSE_NCCL_COMM=0 \
  torchrun --standalone --nproc-per-node=8 src/scripts/train/wave_ep_moe_bench.py \
    --modes rowwise \
    --tokens 16384 \
    --d-model 8192 \
    --hidden-size 8192 \
    --num-experts 64 \
    --top-k 8 \
    --pass-type forward_backward \
    --compile \
    --no-shared-expert \
    --warmup 3 \
    --iters 5 \
    --rowwise-nblocks 256 \
    --balanced-routing deepep \
    --profile
```

DeepEP V2 same-routing profile:

```bash
cd /workspace/OLMo-core

nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  --output=/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-073310 \
  env PYTHONPATH=src:/workspace/ref/DeepEP EP_REUSE_NCCL_COMM=0 \
  torchrun --standalone --nproc-per-node=8 src/scripts/train/wave_ep_moe_bench.py \
    --modes deepep_v2 \
    --tokens 16384 \
    --d-model 8192 \
    --hidden-size 8192 \
    --num-experts 64 \
    --top-k 8 \
    --pass-type forward_backward \
    --compile \
    --no-shared-expert \
    --warmup 3 \
    --iters 5 \
    --deepep-num-sms 32 \
    --profile
```

## Relevant Code Paths

Benchmark harness:

```text
/workspace/OLMo-core/src/scripts/train/wave_ep_moe_bench.py
```

OLMo rowwise EP:

```text
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/comm.py
```

OLMo routed experts and grouped GEMM wrapper:

```text
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/routed_experts.py
```

DeepEP checkout:

```text
/workspace/ref/DeepEP
```

## Same Routing

DeepEP V2 standalone uses this deterministic routing formula:

```python
def _make_balanced_topk_idx(
    *,
    tokens: int,
    top_k: int,
    num_experts: int,
    world_size: int,
    rank: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    local_experts = num_experts // world_size
    token_idx = torch.arange(tokens, device="cuda", dtype=torch.long).view(tokens, 1)
    slot_idx = torch.arange(top_k, device="cuda", dtype=torch.long).view(1, top_k)
    expert_rank = (token_idx + rank + slot_idx) % world_size
    local_expert = (token_idx * top_k + slot_idx) % local_experts
    return (expert_rank * local_experts + local_expert).to(dtype=dtype).contiguous()
```

We added a benchmark-only rowwise flag:

```text
--balanced-routing deepep
```

This installs the same formula in the model-backed rowwise benchmark:

```python
def _install_deepep_balanced_router(block, *, world_size: int) -> None:
    def _make_forward(router):
        def _forward(local_x, scores_only, loss_div_factor=None):
            B, S, _ = local_x.shape
            tokens = B * S
            local_experts = router.num_experts // world_size
            token_idx = torch.arange(tokens, device=local_x.device, dtype=torch.long).view(tokens, 1)
            slot_idx = torch.arange(router.top_k, device=local_x.device, dtype=torch.long).view(1, router.top_k)
            expert_rank = (token_idx + dist.get_rank() + slot_idx) % world_size
            local_expert = (token_idx * router.top_k + slot_idx) % local_experts
            expert_indices = (
                expert_rank * local_experts + local_expert
            ).view(B, S, router.top_k).contiguous()
            expert_weights = torch.full(
                (B, S, router.top_k),
                1.0 / float(router.top_k),
                device=local_x.device,
                dtype=local_x.dtype,
            )
            batch_size_per_expert = torch.bincount(
                expert_indices.reshape(-1),
                minlength=router.num_experts,
            ).to(dtype=torch.long)
            return expert_weights, expert_indices, batch_size_per_expert, None
        return _forward

    block.routed_experts_router.forward = _make_forward(block.routed_experts_router)
```

Conclusion from same-routing run:

```text
Routing mismatch is not the cause of the DeepEP expert GEMM slowdown.
```

## Shared Expert Compute Surface

Both paths call OLMo `RoutedExperts.forward` for the expert MLP. The relevant
code shape is:

```python
# /workspace/OLMo-core/src/olmo_core/nn/moe/v2/routed_experts.py

up_gate = gmm(
    x,
    w_up_gate,
    batch_size_per_expert_tensor,
    trans_b=True,
    input_grad_out=up_proj_input_grad_out,
)

num_valid_rows = batch_size_per_expert_tensor.sum()
h = self.chunk_and_activate(up_gate, num_elements=num_valid_rows)

down = gmm(
    h,
    w_down,
    batch_size_per_expert_tensor,
    trans_b=False,
    out=down_proj_out,
)
```

The `gmm` wrapper uses PyTorch `torch.nn.functional.grouped_mm` when available:

```python
def gmm(a, b, batch_sizes, trans_b=False, out=None, input_grad_out=None):
    if use_torch_grouped_mm():
        b_grouped_mm = b.transpose(1, 2) if trans_b else b
        offs = torch.cumsum(batch_sizes.to(dtype=torch.int32), dim=0, dtype=torch.int32)
        if out is not None or input_grad_out is not None:
            return grouped_mm_with_buffers(
                a,
                b_grouped_mm,
                offs=offs,
                out=out,
                input_grad_out=input_grad_out,
            )
        return F.grouped_mm(a, b_grouped_mm, offs=offs)
```

The profiles show CUTLASS grouped GEMM kernels from PyTorch grouped-mm:

```text
cutlass::device_kernel<at::cuda::detail::enable_3x_kernel_for_sm10<...>>
```

## DeepEP V2 Standalone Forward Shape

In the DeepEP V2 benchmark path, the high-level sequence is:

```python
recv_x, recv_topk_idx, expanded_topk_weights, handle, event = state.buffer.dispatch(
    state.source_input,
    topk_idx=state.topk_idx,
    topk_weights=state.topk_weights,
    num_experts=state.num_experts,
    num_max_tokens_per_rank=state.num_max_tokens_per_rank,
    expert_alignment=state.expert_alignment,
    num_sms=state.num_sms,
    num_qps=state.num_qps,
    async_with_compute_stream=False,
    do_cpu_sync=True,
    do_expand=True,
    use_tma_aligned_col_major_sf=True,
)

batch_size_per_expert = _expanded_expert_counts(handle, state.expert_alignment)
expert_out = state.routed_experts(recv_x, batch_size_per_expert)
weighted_expert_out = expert_out * expanded_topk_weights.reshape(...)
combined_x, _, event = state.buffer.combine(weighted_expert_out, handle=handle, ...)
```

`async=False` means expert compute does not overlap DeepEP dispatch/combine in
this benchmark. The compute stream waits for dispatch before calling
`RoutedExperts`, and combine runs after expert compute.

## Observations And Findings

### 1. Valid row counts match

For this configuration:

```text
tokens/rank * top_k = 16384 * 8 = 131072 valid expert rows per rank
```

Diagnostics showed DeepEP passes `131072` valid expert rows to
`RoutedExperts`. The rowwise path also passes `131072` valid rows. Therefore
the slowdown is not explained by DeepEP computing padded expert rows.

### 2. DeepEP does not reserve SMs during expert GEMM in this run

DeepEP dispatch/combine use the configured `num_sms`, but with `async=False`
the expert MLP is staged sequentially after dispatch. There should not be an
intentional resident DeepEP communication kernel overlapping the expert GEMM.

### 3. Copying `recv_x` into a regular PyTorch allocation did not help

We ran a diagnostic that dispatches with DeepEP, then optionally copies
`recv_x` into a preallocated normal PyTorch tensor before calling the grouped
GEMM. Copying did not improve Linear1; it slightly worsened it.

Rank 0 diagnostic medians:

```text
DeepEP recv_x direct:            Linear1 ~24.704 ms, expert MLP ~44.472 ms
DeepEP recv_x copied/prealloc:   Linear1 ~25.739 ms, expert MLP ~46.313 ms
```

This argues against a simple virtual address alignment or DeepEP allocation
mapping explanation. The DeepEP receive tensor was consistently 2 MiB aligned
in the diagnostic.

### 4. DeepEP `num_sms` mainly changes communication, not Linear1

End-to-end forward+backward with d/h=8192:

```text
num_sms=4:   203.839 ms
num_sms=8:   177.886 ms
num_sms=16:  163.365 ms
num_sms=26:  162.638 ms
num_sms=32:  159.988 ms
num_sms=48:  159.934 ms
num_sms=64:  160.475 ms
```

Manual stage timing showed Linear1 mostly stable from 4 to 32 SMs; combine is
what improves. At very high SM counts, some ranks show noisier/slower Linear1:

```text
num_sms rank0_line1 max_rank_line1 median_rank_line1 rank0_combine max_rank_combine
4       23.844      24.053         23.348            21.948        26.115
8       23.788      23.892         23.561            15.445        17.252
16      23.643      25.198         23.432            11.351        13.471
26      24.491      26.167         23.798             9.061        12.682
32      25.216      26.127         23.850             8.083        13.515
48      27.085      27.793         25.192             8.639        12.847
64      24.542      27.343         23.811             8.491        14.669
```

### 5. Nsight Systems perturbs kernel timings

We saw that a profiled diagnostic run can make the first measured iteration's
GEMM faster than later iterations, while running the same diagnostic without
Nsight is more stable. This means small per-iteration profile differences
should be interpreted carefully.

However, the same-routing profile comparison still shows a consistent DeepEP
expert GEMM slowdown versus rowwise. The rowwise/DeepEP profiles were collected
with the same Nsight methodology.

### 6. Exact CUTLASS kernel symbols match

We compared the full demangled CUTLASS grouped-GEMM symbols, not just shortened
Nsight names. Rowwise and DeepEP use the same three symbols:

```text
symbol sha256 prefix    rowwise avg ms    deepep avg ms
7a94eb208175eab7       15.743            20.389
977810ce919de69a       14.740            19.864
8e424f63c5dd5bf9       13.706            18.178
```

Each profile has exactly these three CUTLASS grouped-GEMM symbols; there are no
rowwise-only or DeepEP-only CUTLASS grouped-GEMM symbols.

Interpretation:

```text
The DeepEP slowdown is not because PyTorch selected a different CUTLASS
grouped-GEMM kernel template. The same kernel templates run slower in the
DeepEP path.
```

### 7. Explicit expert buffers in DeepEP do not fix the GEMM gap

We added a DeepEP standalone ablation:

```text
--deepep-expert-buffer-mode all
```

This passes rowwise-style explicit buffers into `RoutedExperts.forward`:

```python
expert_out = state.routed_experts(
    recv_x_for_experts,
    batch_size_per_expert,
    down_proj_out=torch.empty_like(recv_x),
    up_proj_input_grad_out=recv_x_for_experts.detach(),
)
```

Benchmark:

```text
DeepEP default buffers:       158.838 ms/iter
DeepEP explicit buffers all:  161.043 ms/iter benchmark-only
DeepEP explicit buffers all:  161.410 ms/iter profile
```

Profile files:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_explicit_buffers_all_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-080116.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_explicit_buffers_all_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-080116.sqlite
```

Forward grouped GEMM timings:

```text
deepep default
  iter 0: linear1 median/max 23.506/24.145 ms, linear2 median/max 11.774/12.163 ms
  steady: linear1 median/max 29.850/36.214 ms, linear2 median/max 13.769/18.155 ms

deepep explicit buffers all
  iter 0: linear1 median/max 23.360/24.005 ms, linear2 median/max 11.803/12.030 ms
  steady: linear1 median/max 30.436/35.222 ms, linear2 median/max 13.840/17.084 ms
```

Interpretation:

```text
The explicit-buffer call-boundary difference does not explain the DeepEP
forward GEMM slowdown. It slightly increases end-to-end time and memory in this
standalone benchmark, and the steady-state Linear1/Linear2 gap remains.
```

### 8. Fake pre-dispatch expert forwards are captured in profile

We added a diagnostic flag:

```text
--deepep-pre-dispatch-expert-iters 3
```

When profiling, this starts the CUDA profiler before the fake expert forwards,
so the fake `RoutedExperts.forward` kernels are inside the Nsight capture range.
The fake input is expert-major and uses rowwise-style explicit expert buffers:

```python
valid_rows = tokens * top_k
fake_x = torch.randn(valid_rows, d_model, device="cuda", dtype=bf16)
batch_size_per_expert = torch.tensor(
    [16384, 16384, 16384, 16384, 16384, 16384, 16384, 16384],
    device="cuda",
    dtype=torch.int32,
)

state.routed_experts(
    fake_x.requires_grad_(True),
    batch_size_per_expert,
    down_proj_out=torch.empty_like(fake_x),
    up_proj_input_grad_out=fake_x.detach(),
)
```

The same probe was also added to the rowwise benchmark path using the actual
post-EP-sharding `block.routed_experts` module. This lets us compare fake expert
compute before either backend runs any dispatch/communication.

Clean diagnostic profile command used `--warmup 0` so the order is:

```text
fake forward 0
fake forward 1
fake forward 2
real DeepEP fwd+bwd iter 0
real DeepEP fwd+bwd iter 1
...
```

Profile files:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_pre_dispatch_3x_experts_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-082413.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_pre_dispatch_3x_experts_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-082413.sqlite

/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_pre_dispatch_3x_experts_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-080922.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_pre_dispatch_3x_experts_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-080922.sqlite
```

Parsed CUTLASS grouped-GEMM comparison:

```text
                         rowwise median/max       deepep median/max
fake0_L1                 21.146 / 21.365 ms       23.467 / 24.132 ms
fake0_L2                  9.786 / 10.512 ms       11.738 / 12.049 ms
fake1_L1                 20.641 / 21.437 ms       23.414 / 24.175 ms
fake1_L2                  9.726 / 10.005 ms       11.751 / 12.178 ms
fake2_L1                 20.826 / 21.150 ms       23.525 / 24.044 ms
fake2_L2                  9.689 /  9.932 ms       12.127 / 12.549 ms

iter0_fwd_L1             21.007 / 21.726 ms       23.557 / 24.212 ms
iter0_fwd_L2              9.600 / 10.253 ms       11.863 / 12.105 ms
iter1_fwd_L1             21.231 / 21.941 ms       24.207 / 27.596 ms
iter1_fwd_L2              9.759 / 10.267 ms       11.760 / 13.832 ms
iter2_fwd_L1             21.042 / 22.065 ms       28.512 / 30.815 ms
iter2_fwd_L2              9.889 / 10.090 ms       12.851 / 14.646 ms
iter3_fwd_L1             20.812 / 21.714 ms       30.727 / 33.713 ms
iter3_fwd_L2              9.719 / 10.401 ms       13.614 / 16.758 ms
iter4_fwd_L1             21.457 / 21.813 ms       30.864 / 34.699 ms
iter4_fwd_L2              9.841 / 10.351 ms       14.237 / 17.084 ms
```

Interpretation:

```text
The slowdown is not simply "after the first DeepEP dispatch." The rowwise fake
pre-dispatch expert forwards run at rowwise speed (~20.6-21.1 ms Linear1), while
DeepEP fake pre-dispatch expert forwards run at DeepEP first-iteration speed
(~23.4-23.5 ms Linear1), before either backend runs dispatch/communication.

The larger steady-state slowdown (~30 ms Linear1) appears only after a couple of
real DeepEP forward/backward iterations. This points away from a single
first-comm poisoning event. There seem to be two effects:

1. DeepEP standalone benchmark context is already slower than rowwise for fake
   expert-only compute, before DeepEP communication.
2. Repeated real DeepEP fwd+bwd iterations further degrade Linear1/Linear2
   timings into the ~30 ms / ~14 ms steady-state band.
```

### 9. Disabling `torch.compile` does not remove the fake expert gap

We repeated the fake pre-dispatch expert probe without `--compile` for both
rowwise and DeepEP. The run used `--warmup 0 --iters 1` to keep the profiles
small. Rowwise again produced a valid report and benchmark line before the known
post-run teardown segfault.

Profile files:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_pre_dispatch_3x_experts_nocompile_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_20260625-083048.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_pre_dispatch_3x_experts_nocompile_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_20260625-083048.sqlite

/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_pre_dispatch_3x_experts_nocompile_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_20260625-083138.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_pre_dispatch_3x_experts_nocompile_warmup0_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_20260625-083138.sqlite
```

Parsed fake forward GEMMs:

```text
                         rowwise no-compile       deepep no-compile
fake0_L1                 20.781 / 21.256 ms       23.308 / 24.012 ms
fake0_L2                  9.793 / 10.191 ms       11.736 / 12.019 ms
fake1_L1                 20.743 / 21.106 ms       23.337 / 23.971 ms
fake1_L2                  9.730 / 10.138 ms       12.115 / 14.258 ms
fake2_L1                 20.940 / 21.658 ms       24.731 / 27.705 ms
fake2_L2                  9.383 /  9.805 ms       14.488 / 16.038 ms

iter0_fwd_L1             21.463 / 22.040 ms       23.483 / 24.037 ms
iter0_fwd_L2              9.498 / 10.352 ms       11.711 / 12.285 ms
```

Interpretation:

```text
The rowwise-vs-DeepEP fake expert gap is not caused by `torch.compile`.
With compile disabled, fake rowwise expert-only L1 remains ~20.8 ms, while fake
DeepEP expert-only L1 remains ~23.3 ms before any DeepEP communication.
```

## Same-Routing Profile Kernel Parse

From the two same-routing profiles:

```text
rowwise profile:
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-073201.sqlite

deepep profile:
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-073310.sqlite
```

Forward grouped GEMM timings parsed from CUTLASS `device_kernel` entries:

```text
PROFILE rowwise
dev0 grouped GEMMs first 14:
[20.776, 9.291, 7.833, 10.427, 19.919, 19.028, 20.654, 9.325, 8.169, 10.453, 19.511, 19.760, 20.963, 9.426]

fwd line1 by device:
[20.776, 21.493, 20.887, 21.298, 19.929, 20.557, 19.998, 20.958]
fwd line1 median/max: 20.831 / 21.493 ms

fwd linear2 median/max: 9.580 / 10.519 ms

PROFILE deepep
dev0 grouped GEMMs first 14:
[23.557, 11.739, 12.705, 12.211, 24.021, 26.769, 32.263, 13.395, 11.654, 11.775, 23.953, 26.087, 29.217, 13.858]

fwd line1 by device:
[23.557, 23.686, 23.586, 22.670, 23.454, 22.846, 24.145, 23.108]
fwd line1 median/max: 23.506 / 24.145 ms

fwd linear2 median/max: 11.774 / 12.163 ms
```

## What We Have Ruled Out

Likely not the root cause:

- Different deterministic routing pattern: fixed by `--balanced-routing deepep`.
- Padded expert rows: both pass 131072 valid rows to expert compute.
- Intentional DeepEP comm/GEMM overlap: DeepEP is run with `async=False`.
- Different CUTLASS grouped-GEMM template: full demangled symbol hashes match.
- Explicit-vs-implicit expert output buffers: forcing DeepEP explicit buffers
  does not improve Linear1/Linear2 and slightly worsens end-to-end time.
- "Only after the first DeepEP dispatch": fake pre-dispatch expert forwards are
  already slower than rowwise, and the larger steady-state slowdown appears only
  after multiple real DeepEP fwd+bwd iterations.
- `torch.compile`: disabling compile does not remove the fake expert-only
  rowwise-vs-DeepEP gap.
- Simple receive-buffer address alignment: DeepEP `recv_x` is 2 MiB aligned.
- Simple "copy into normal PyTorch tensor" fix: preallocated copy did not
  improve Linear1.
- DeepEP `num_sms` alone: lower/higher SM counts mainly affect
  dispatch/combine and do not close the Linear1 gap.

## Capacity-Factor Probe

### Rowwise OLMo capacity factor

We tested OLMo rowwise with the same routing but a much larger capacity:

```text
--capacity-factor 3.0
```

This was intended to reveal whether rowwise expert GEMM speed depends on
padding/capacity. It does not appear to affect the forward grouped GEMMs:

```text
rowwise cap=1.25 forward Linear1 median/max: 20.831 / 21.493 ms
rowwise cap=3.00 forward Linear1 median/max: 20.860 / 21.745 ms

rowwise cap=1.25 forward Linear2 median/max:  9.580 / 10.519 ms
rowwise cap=3.00 forward Linear2 median/max:  9.689 / 10.234 ms
```

But end-to-end rowwise gets slower and memory grows:

```text
rowwise cap=1.25: ~110.6 ms/iter, max_mem ~27.50 GiB
rowwise cap=3.00: ~117-120 ms/iter, max_mem 41-47 GiB
```

Profile file:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/rowwise_same_routing_cap3_forward_backward_ep8_16k_d8192_h8192_topk8_nblocks256_compile_20260625-074300.nsys-rep
```

Aggregated kernel timings show the slowdown is mostly activation-side, not
GEMM-side:

```text
rowwise cap=1.25:
  triton_poi_fused_mul_silu_split_0                         avg ~1.291 ms
  triton_poi_fused_cat_mul_silu_silu_backward_split_0        avg ~4.518 ms

rowwise cap=3.00:
  triton_poi_fused_mul_silu_split_0                         avg ~3.037 ms
  triton_poi_fused_cat_mul_silu_silu_backward_split_0        avg ~10.751 ms
```

Interpretation:

```text
Regular rowwise grouped GEMM is range/count-aware, but its SwiGLU forward and
backward kernels appear to operate over the larger padded capacity tensor.
```

This is useful but separate from the DeepEP expert GEMM question. Even at
capacity 3.0, rowwise forward Linear1 remains faster than DeepEP's same-routing
Linear1 (~21.3 ms steady vs ~29.9 ms steady).

### DeepEP `num_max_tokens_per_rank` overprovisioning

We then tested the analogous DeepEP-side capacity probe by adding:

```text
--deepep-max-tokens-factor 3.0
```

This sets DeepEP `ElasticBuffer(num_max_tokens_per_rank=49152)` while keeping
the actual input tokens/rank at 16384.

Command:

```bash
cd /workspace/OLMo-core

nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  --output=/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_maxtok3_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-074912 \
  env PYTHONPATH=src:/workspace/ref/DeepEP EP_REUSE_NCCL_COMM=0 \
  torchrun --standalone --nproc-per-node=8 src/scripts/train/wave_ep_moe_bench.py \
    --modes deepep_v2 \
    --tokens 16384 \
    --d-model 8192 \
    --hidden-size 8192 \
    --num-experts 64 \
    --top-k 8 \
    --pass-type forward_backward \
    --compile \
    --no-shared-expert \
    --warmup 3 \
    --iters 5 \
    --deepep-num-sms 32 \
    --deepep-max-tokens-factor 3.0 \
    --profile
```

Results:

```text
DeepEP max_tokens_factor=1.0 benchmark: 158.838 ms/iter
DeepEP max_tokens_factor=3.0 benchmark: 161.900 ms/iter
DeepEP max_tokens_factor=3.0 profile:   157.486 ms/iter

DeepEP max_tokens_factor=1.0 max_mem: 22.77 GiB
DeepEP max_tokens_factor=3.0 max_mem: 22.77 GiB
```

Profile files:

```text
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_maxtok3_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-074912.nsys-rep
/workspace/tasks/june24/scratch/nsys_profiles/tmp/deepep_v2_same_routing_maxtok3_forward_backward_ep8_16k_d8192_h8192_topk8_sms32_compile_20260625-074912.sqlite
```

Forward grouped GEMM timings by measured iteration:

```text
deepep max_tokens_factor=1.0
  iter 0: linear1 median/max 23.506/24.145 ms, linear2 median/max 11.774/12.163 ms
  steady: linear1 median/max 29.850/36.214 ms, linear2 median/max 13.769/18.155 ms

deepep max_tokens_factor=3.0
  iter 0: linear1 median/max 23.537/24.192 ms, linear2 median/max 11.818/12.133 ms
  steady: linear1 median/max 29.802/33.495 ms, linear2 median/max 13.999/16.726 ms
```

DeepEP activation kernels also did not grow with the larger max-token setting:

```text
DeepEP max_tokens_factor=1.0:
  triton_poi_fused_mul_silu_split                     avg 1.495 ms
  triton_poi_fused_cat_mul_silu_silu_backward_split    avg 5.112 ms

DeepEP max_tokens_factor=3.0:
  triton_poi_fused_mul_silu_split                     avg 1.468 ms
  triton_poi_fused_cat_mul_silu_silu_backward_split    avg 5.017 ms
```

Interpretation:

```text
DeepEP's max-token overprovisioning is not the cause of the expert GEMM
slowdown. The DeepEP GEMM slowdown and the iteration-0-vs-steady-state behavior
are essentially unchanged at max_tokens_factor=3.0.
```

Still plausible / unknown:

- Different physical memory placement, cache state, or memory subsystem effects
  introduced by DeepEP dispatch output even after address alignment looks good.
- Different `RoutedExperts` compilation context between model-backed rowwise and
  standalone DeepEP benchmark.
- Different `grouped_mm` output-buffer behavior. Rowwise passes explicit
  `input_grad_out` and `out` buffers from its rowwise buffers; DeepEP standalone
  generally lets `RoutedExperts` allocate outputs internally.
- Difference in tensor strides, storage aliases, or autograd metadata reaching
  `torch.nn.functional.grouped_mm`.
- Nsight perturbation hiding or amplifying part of the effect, though the
  benchmark-level gap exists outside of profile inspection.

## Questions For Expert

1. What PyTorch/CUTLASS grouped-mm conditions can make identical-looking expert
   GEMM shapes differ by ~10-15%?
2. Could the source tensor's allocation provenance or recent producer kernel
   (DeepEP dispatch) affect CUTLASS grouped GEMM performance even with the same
   shape, counts, dtype, and 2 MiB alignment?
3. Are explicit `out=` / `input_grad_out=` buffers expected to improve PyTorch
   grouped-mm performance versus internally allocated outputs?
4. Are there CUTLASS grouped GEMM heuristics or runtime metadata that could
   differ between the rowwise model-backed compiled function and the standalone
   DeepEP benchmark compiled function?
5. Is there a reliable way to collect lower-level counters for these kernels on
   B300 in this environment? Nsight GPU metrics reported insufficient privilege.
6. Is DeepEP's `use_tma_aligned_col_major_sf=True` or dispatch output layout
   expected to interact with BF16 grouped GEMM performance?

## Minimal Next Experiments

Recommended next ablations:

1. Force DeepEP standalone `RoutedExperts.forward` to use explicit preallocated
   `up_gate` and `down` buffers, matching rowwise's explicit buffer style.
2. Run rowwise expert compute on a tensor produced by a synthetic DeepEP-like
   copy/fill kernel without DeepEP transport, to isolate "producer kernel cache
   state" from DeepEP metadata.
3. Compare `torch.compile` disabled for both paths using direct CUDA event
   timing around Linear1/Linear2.
4. Dump tensor metadata immediately before `gmm`: shape, stride, storage offset,
   data pointer, `requires_grad`, aliasing, and whether `out` /
   `input_grad_out` are passed.
5. Try a controlled microbenchmark that calls the same `gmm` function with the
   same `x`, weights, counts, and explicit/implicit output buffers to isolate
   output-buffer effects.

## 2026-06-25 DeepEP Import/Buffer Ablation

Added a diagnostic flag to `wave_ep_moe_bench.py`:

```text
--deepep-skip-import-buffer-for-pre-dispatch-probe
```

For `--modes deepep_v2`, this skips `_import_deepep(...)` and skips
`deep_ep.ElasticBuffer(...)`, builds only the standalone local `RoutedExperts`
module, runs fake pre-dispatch expert probes, and returns before any real
DeepEP dispatch/combine.

Config:

```text
ranks=8
tokens/rank=16384
d_model=8192
hidden_size=8192
experts=64
local_experts=8
top_k=8
pass_type=forward_backward
compile=none
pre_dispatch_expert_iters=8
```

Normal DeepEP path, with import + ElasticBuffer:

```text
max_rank_ms=[621.511, 45.890, 53.418, 55.549, 54.205, 52.346, 52.327, 51.193]
```

Diagnostic path, no DeepEP import and no ElasticBuffer:

```text
max_rank_ms=[305.837, 51.655, 51.561, 58.256, 95.508, 56.609, 61.393, 53.813]
```

Interpretation:

```text
Skipping DeepEP import and ElasticBuffer construction does not restore rowwise
fake expert speed. The steady fake full RoutedExperts.forward time remains in
the same range as normal DeepEP and far above the rowwise fake-probe steady time
observed earlier (~37 ms max-rank full forward).
```

This rules out DeepEP import/buffer construction as the primary cause of the
initial fake expert-only slowdown. The next factor to isolate is the standalone
local-only `RoutedExperts` construction/allocation path versus rowwise's
model-backed `RoutedExperts` after `apply_ep(...)`.

## 2026-06-25 Root Cause: Weight Initialization / Compressibility

Added an isolated script:

```text
/workspace/OLMo-core/src/scripts/train/routed_experts_weight_init_probe.py
```

This script avoids DeepEP, NVSHMEM, rowwise EP, and the full MoE benchmark
harness. It builds a local-only `RoutedExperts` module and times the same fake
expert forward call surface while varying only local expert weight
initialization.

Command:

```bash
cd /workspace/OLMo-core
PYTHONPATH=src torchrun --standalone --nproc-per-node=8 \
  src/scripts/train/routed_experts_weight_init_probe.py \
  --d-model 8192 \
  --hidden-size 8192 \
  --local-experts 8 \
  --rows-per-expert 16384 \
  --warmup 2 \
  --iters 5 \
  --init-modes empty normal zero fill
```

Results:

```text
PROBE init=empty  max_rank_ms=[37.671, 38.292, 37.729, 37.724, 37.601] median=37.724 ms
PROBE init=normal max_rank_ms=[52.491, 53.498, 52.392, 52.473, 50.927] median=52.473 ms
PROBE init=zero   max_rank_ms=[38.173, 37.718, 37.300, 37.668, 37.254] median=37.668 ms
PROBE init=fill   max_rank_ms=[37.216, 37.315, 37.330, 37.943, 38.202] median=37.330 ms
```

Additional random initializers:

```text
PROBE init=normal  max_rank_ms=[52.696, 52.592, 54.405, 53.368, 51.720] median=52.696 ms
PROBE init=uniform max_rank_ms=[54.952, 52.887, 51.862, 54.189, 52.191] median=52.887 ms
PROBE init=rand_sign max_rank_ms=[43.629, 45.006, 44.808, 43.585, 45.169] median=44.808 ms
PROBE init=normal1 max_rank_ms=[57.631, 58.115, 53.418, 53.850, 54.683] median=54.683 ms
PROBE init=fill    max_rank_ms=[37.676, 37.353, 37.571, 37.540, 37.743] median=37.571 ms
```

`uniform(-0.02, 0.02)` behaves like `normal(0, 0.02)`, so the effect is not
specific to Gaussian random initialization. Random sign, which has entropy but
only two values, lands between constant-fill and continuous-random
initializers.

Additional harness ablations:

```text
deepep standalone source, no DeepEP import/buffer, weight_init=empty:
  max_rank_ms=[315.242, 38.753, 38.336, 38.998, 50.823, 38.865, 50.772, 59.045]

rowwise_apply_ep source, no DeepEP import/buffer, weight_init=empty:
  max_rank_ms=[349.393, 37.649, 37.195, 39.335, 38.925, 38.707, 38.716, 38.961]

rowwise_apply_ep source, no DeepEP import/buffer, weight_init=normal:
  max_rank_ms=[414.367, 45.984, 52.465, 56.298, 53.206, 53.500, 53.914, 54.273]

rowwise real fake probe, model_local_expert_weight_init=normal:
  max_rank_ms=[284.310, 46.184, 52.405, 53.927, 51.609, 52.279, 53.138, 51.720]
```

Conclusion:

```text
The apparent DeepEP expert GEMM slowdown was not caused by DeepEP import,
ElasticBuffer construction, routing, padding, torch.compile, or a different
CUTLASS kernel template. It was primarily caused by comparing realistic random
normal-initialized DeepEP standalone expert weights against rowwise
apply_ep-created local weights that were left as torch.empty().

Random normal BF16 weights make the isolated RoutedExperts forward ~52 ms
max-rank, while empty/zero/constant-fill weights run ~37-38 ms. The likely
hardware explanation is data compressibility / memory-system behavior:
empty/zero/constant tensors are highly compressible or allocator-reused in a
favorable state, while normal random weights are not.
```

Impact on previous milestone:

```text
The previous conclusion that rowwise expert GEMM was intrinsically faster than
DeepEP expert GEMM was invalid. The rowwise benchmark path must initialize or
load realistic local expert weights after apply_ep(...) before comparing expert
GEMM timings or end-to-end backend performance.
```

## 2026-06-25 Minimal Single grouped_mm/mm Repro

Replaced the isolated probe with a PyTorch-only minimum reproducer:

```text
/workspace/OLMo-core/src/scripts/train/routed_experts_weight_init_probe.py
```

It imports only PyTorch and runs exactly one grouped GEMM or one regular dense
GEMM per iteration:

```python
torch.nn.functional.grouped_mm(x, weight, offs=offs)
torch.mm(x, weight)
```

No OLMo imports, no `RoutedExperts`, no activation, no second GEMM, no DeepEP,
no NVSHMEM, and no rowwise EP.

Command:

```bash
cd /workspace/OLMo-core
python \
  src/scripts/train/routed_experts_weight_init_probe.py \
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
grouped_mm empty:     median = 30.213 ms
grouped_mm normal:    median = 31.059 ms
grouped_mm uniform:   median = 31.682 ms
grouped_mm rand_sign: median = 25.979 ms
grouped_mm zero:      median = 18.896 ms
grouped_mm fill:      median = 20.606 ms

mm empty:             median = 24.321 ms
mm normal:            median = 24.724 ms
mm uniform:           median = 25.829 ms
mm rand_sign:         median = 24.160 ms
mm zero:              median = 19.424 ms
mm fill:              median = 24.350 ms
```

Interpretation:

```text
The one-GEMM minimum repro confirms data-dependent grouped_mm performance.
For grouped_mm, zero/constant weights are much faster, random-sign weights are
in between, and continuous random weights are slower. Regular torch.mm also
shows a zero-weight speedup, but constant fill is normal-speed there. In the
single grouped-GEMM case, torch.empty() behaves like continuous-random rather
than like zero/fill, so the full RoutedExperts empty-vs-normal gap also
includes effects from the second GEMM and activation path.
```

## 2026-06-25 Corrected Rowwise vs DeepEP V2 Benchmark

Restored the backend benchmark to the intended comparison shape after the
weight-initialization finding:

```text
8x B300 single node
tokens/rank=16384
d_model=8192
hidden_size=8192
num_experts=64
local_experts/rank=8
top_k=8
dtype=bf16
compile=expert modules
warmup=3
iters=5
shared_expert=false
balanced_routing=deepep

rowwise:
  rowwise_nblocks=256
  model_local_expert_weight_init=normal

deepep_v2:
  num_sms=32
  num_qps=129
  expert_alignment=1
  max_tokens_factor=1.0
  expert_buffer_mode=none
  async=false
  do_cpu_sync=true
```

Corrected results:

```text
forward:
  rowwise:    56.411 ms, 2.324M global tokens/s, max_mem 27.50 GiB
  deepep_v2:  55.116 ms, 2.378M global tokens/s, max_mem 11.26 GiB

backward:
  rowwise:   104.717 ms, 1.252M global tokens/s, max_mem 27.50 GiB
  deepep_v2:  96.834 ms, 1.354M global tokens/s, max_mem 22.77 GiB

forward_backward:
  rowwise:   166.360 ms, 0.788M global tokens/s, max_mem 27.50 GiB
  deepep_v2: 162.546 ms, 0.806M global tokens/s, max_mem 22.77 GiB
```

Log files:

```text
/workspace/tasks/june24/scratch/rowwise_same_routing_normalweights_large_forward_8k_nblocks256_compile_20260625-094624.log
/workspace/tasks/june24/scratch/rowwise_same_routing_normalweights_large_backward_8k_nblocks256_compile_20260625-094815.log
/workspace/tasks/june24/scratch/rowwise_same_routing_normalweights_large_fb_8k_nblocks256_compile_20260625-094405.log
/workspace/tasks/june24/scratch/deepep_v2_same_routing_normalweights_large_forward_8k_sms32_compile_20260625-094719.log
/workspace/tasks/june24/scratch/deepep_v2_same_routing_normalweights_large_backward_8k_sms32_compile_20260625-094909.log
/workspace/tasks/june24/scratch/deepep_v2_same_routing_normalweights_large_fb_8k_sms32_compile_20260625-094516.log
```

Interpretation:

```text
Once rowwise initializes local expert weights with normal random values after
apply_ep(...), the old rowwise advantage disappears. DeepEP V2 is slightly
faster on this same-routing, no-wave, single-node NVLink large benchmark and
uses less memory. The earlier rowwise-vs-DeepEP profile comparison was biased
by rowwise timing torch.empty() local expert weights.

The rowwise runs still print the benchmark result before hitting the known
NVSHMEM teardown segfault/collective-launch cleanup issue.
```
