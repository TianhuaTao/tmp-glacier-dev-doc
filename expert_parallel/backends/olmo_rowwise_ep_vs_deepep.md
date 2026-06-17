# OLMo Rowwise EP vs DeepEP

Date: 2026-06-16

## Scope

This compares OLMo-core's current rowwise EP no-sync implementation with the
DeepEP repository cloned at:

```text
/workspace/ref/DeepEP
```

Versions inspected:

```text
OLMo-core: cc9a3e35d8553daf29146d550b519d1102166e8a
DeepEP:    af9a0403188392824fc3057452822235873e0612
```

DeepEP has two relevant generations:

- current V2: `ElasticBuffer`, JIT kernels, NCCL Gin backend
- legacy V1: `Buffer`, NVSHMEM-based normal and low-latency kernels

Most of the comparison below is against current DeepEP V2. Legacy DeepEP is
called out where it is closer to OLMo's NVSHMEM substrate.

## Short Answer

OLMo rowwise EP is a model-integrated training runtime. It owns routing,
tail-capacity policy, symmetric-buffer lifetime, autograd, routed expert
execution, rowwise FP8 expert compute, and pipeline/TBO interactions.

DeepEP is a standalone EP communication library. It exposes high-performance
`dispatch()` and `combine()` through a reusable communication buffer and handle.
Current DeepEP V2 moved the main EP backend from NVSHMEM to NCCL Gin and hides
most layout and transport details behind `ElasticBuffer`.

They solve overlapping but different layers of the stack:

```text
OLMo rowwise EP:
  transformer block policy + route maps + comm + experts + backward lifetimes

DeepEP:
  optimized EP dispatch/combine transport + layout metadata + overlap events
```

This means DeepEP is not a drop-in replacement for OLMo's rowwise path. It is a
serious candidate backend, but adopting it would be a backend integration
project, not a wrapper swap.

## Backend Model

| Area | OLMo rowwise EP | DeepEP V2 |
| --- | --- | --- |
| Main backend | OLMo-owned NVSHMEM symmetric memory | NCCL Gin backend |
| Public API level | Internal model/autograd path | Standalone `ElasticBuffer.dispatch/combine` |
| Kernel build | OLMo CUDA extension | JIT-compiled DeepEP kernels |
| Process group shape | NVSHMEM bootstrap world is intended to be exactly the EP_MP group | Reuses a torch/NCCL process group and derives logical scale-up/scale-out domains |
| Transport surface | Explicit rowwise PUT/GET wrappers | Dispatch/combine library calls; transport details hidden |
| Legacy overlap | N/A for DeepEP V2 comparison | DeepEP V1 is NVSHMEM-based and closer in substrate |

The strategic backend difference is important. OLMo's local notes explicitly
keep NVSHMEM for the current EP rowwise no-sync path because the EP world is
narrow and the operation is custom row movement. DeepEP V2 made the opposite
library-level move: use NCCL Gin so it can reuse NCCL communicators and scale to
larger EP domains.

## Routing And Layout

OLMo builds explicit route maps:

```text
dst_ranks: [N, K]
dst_rows:  [N, K]
```

`build_rowwise_route_maps()` takes router expert IDs, capacity-approved splits,
and the source/destination keep matrix. It encodes dropped or invalid routes as
`-1`, and computes destination rows in a rank-major local-expert buffer.

The normal rowwise path is:

```text
router counts
  -> fixed rank capacity
  -> sync allowed splits and tail-drop decisions
  -> build [N, K] dst_ranks/dst_rows
  -> rowwise dispatch
  -> local routed experts
  -> rowwise weighted combine
```

DeepEP V2 takes the higher-level inputs:

```text
x
topk_idx:     [num_tokens, num_topk]
topk_weights: [num_tokens, num_topk]
num_experts
num_max_tokens_per_rank
expert_alignment
```

It computes the communication layout internally and returns an `EPHandle`
containing routing metadata such as `recv_src_metadata`,
`dst_buffer_slot_idx`, per-expert receive counts, prefix sums, and cached
top-k indices. A cached handle can be reused to skip layout recomputation and
CPU synchronization.

The main contrast:

- OLMo makes route placement an explicit part of the model runtime.
- DeepEP makes route placement an internal property of the communication
  handle.

This affects integration. OLMo's routed expert code already expects
`padded_batch_size_per_local_expert` and rank-major expert input shaped by its
own capacity policy. A DeepEP integration would need to consume DeepEP's
`num_recv_tokens_per_expert_list` / prefix metadata and prove it matches the
grouped-mm layout OLMo needs.

## Dispatch And Combine Semantics

OLMo separates logical MoE operations from NVSHMEM transport direction:

| Logical site | OLMo transport |
| --- | --- |
| dispatch forward | PUT |
| combine forward | GET |
| combine backward | PUT |
| dispatch backward | GET |

The Python autograd nodes expose that directly:

- `_DispatchRowwiseAutograd`
- `_RowwiseCombineWeightedAutograd`
- `_DispatchRowwiseFP8Autograd`
- `_RowwiseCombineWeightedFP8Autograd`
- `_RowwiseFP8DispatchExpertsCombineAutograd`

DeepEP exposes the logical operations:

```text
dispatch forward -> buffer.dispatch(...)
dispatch backward -> buffer.combine(...)
combine forward -> buffer.combine(...)
combine backward -> buffer.dispatch(...)
```

The high-level transpose relationship is the same. The difference is where it
lives. In OLMo, the transpose is encoded in custom autograd nodes that own
symm-memory staging and lease release. In DeepEP, the library exposes reusable
dispatch/combine calls plus a handle; framework code is responsible for wrapping
them into its training autograd/lifetime model.

## Buffer Lifetime

OLMo has a dedicated lease system because some symmetric-memory payloads become
autograd-visible:

```text
rowwise dispatch forward writes dispatch_out
  -> routed grouped-mm saves dispatch_out as Wgrad input
  -> later backward reads it
```

Without leases, a later forward can reuse the same symmetric storage before the
matching backward runs. This is especially easy under PP schedules.

Current OLMo leases can cover:

- BF16 `dispatch_out`
- FP8 `dispatch_out_q`
- FP8 `dispatch_out_scales`
- optional BF16 `combine_out`
- optional BF16 `combine_gather`

DeepEP's `ElasticBuffer` owns communication buffer allocation and returns
output tensors plus `EventOverlap`. It does not know OLMo's grouped-mm Wgrad
lifetime, activation checkpointing policy, PP high-water, or per-block lease
pools. A DeepEP backend in OLMo would still need an OLMo-side lifetime plan for
any tensor that expert compute saves for backward.

## FP8

OLMo's rowwise FP8 path is tightly integrated with expert compute:

- dispatch payload is MXFP8 q/scales
- combine payload is also MXFP8 q/scales, then dequantized/reduced locally
- routed expert grouped-mm consumes prequantized LHS/RHS where possible
- expert weights and transposed weights are cached/prequantized
- the fused FP8 autograd node can cover:

```text
dispatch -> up/gate grouped-mm -> SwiGLU -> down grouped-mm -> combine
```

This is not only a communication optimization. It is a memory/lifetime and
autograd design for the whole routed MoE core.

DeepEP V2 supports FP8 dispatch by accepting `x` as `(data, scale_factors)` and
by sizing the `ElasticBuffer` with `use_fp8_dispatch=True`. The README's V2
performance configuration is FP8 dispatching and BF16 combining. The public
`combine()` API takes BF16 `x`, so it does not directly match OLMo's current
"FP8 dispatch plus FP8 combine payload" shape.

That mismatch is likely the biggest FP8 integration issue:

```text
OLMo:
  FP8 dispatch payload + FP8 combine payload + FP8-aware expert autograd

DeepEP V2:
  FP8 dispatch payload + BF16 combine payload at the public API level
```

For a first DeepEP experiment, BF16 rowwise EP is the cleaner target. FP8 would
need either a layout/dtype bridge or a conscious reduction in what OLMo's FP8
path currently preserves.

## Overlap, TBO, And Scheduling

OLMo has a rowwise no-sync TBO path separate from normal rowwise forward:

```text
ep_no_sync_tbo_rowwise.py
```

It stages work across two lanes and uses explicit stream/order handling. Rowwise
FP8 is currently disabled for TBO because per-lane q/scale buffers and lifetime
handling are not implemented.

DeepEP V2 provides overlap controls:

- `previous_event`
- `previous_event_before_epilogue`
- `async_with_compute_stream`
- `allocate_on_comm_stream`
- `EventOverlap.current_stream_wait()`

Those are good primitives, but they do not encode OLMo's block-level TBO
schedule. Porting OLMo TBO to DeepEP would require mapping the staged OLMo
A/D/E/C/tail lifecycle onto DeepEP events and handles.

## What DeepEP Would Improve

DeepEP is attractive where OLMo's current rowwise path is weakest:

- less OLMo-owned transport code to maintain
- current backend uses NCCL communicator semantics instead of an NVSHMEM
  bootstrap world
- stronger standalone benchmark and test surface for EP transport
- analytical SM/QP selection in V2
- larger scale-up/scale-out domain design
- built-in handle caching and async event API

The communicator model is the especially appealing part. OLMo's notes already
identify NCCL-like process-group semantics as the cleaner long-term substrate
for multi-axis systems.

## What OLMo Currently Does That DeepEP Does Not Replace

DeepEP does not replace these OLMo responsibilities:

- deciding rowwise no-sync vs sync EP vs TBO vs eval fallback
- synchronizing tail-drop/capacity policy with training metrics
- preserving autograd-visible buffers across PP schedules
- integrating routed/shared expert compute streams
- supporting OLMo's rowwise FP8 expert-compute path end to end
- mapping checkpointing/recompute policy to scratch vs lifetime storage
- attaching OLMo auxiliary router losses and train-module metrics

DeepEP is best thought of as a candidate EP transport backend, not as a full
MoE block implementation.

## Integration Sketch

A realistic migration path would be:

1. Add a backend interface under the rowwise no-sync path while leaving the
   current NVSHMEM backend as baseline.
2. Prototype BF16 dispatch/combine with DeepEP V2 in a non-TBO, no-PP setup.
3. Use DeepEP's per-expert receive metadata to drive OLMo grouped-mm offsets,
   and compare against OLMo's existing `padded_batch_size_per_local_expert`.
4. Wrap DeepEP `dispatch/combine` in OLMo autograd functions that store the
   `EPHandle` on `ctx`.
5. Reintroduce OLMo lifetime leases or an equivalent ownership plan for tensors
   saved by grouped-mm backward.
6. Benchmark memory, correctness, and step time against the current NVSHMEM
   rowwise backend.
7. Only then attempt rowwise FP8 and TBO.

The expected first comparison should be:

```text
OLMo BF16 no-sync rowwise NVSHMEM
vs
OLMo BF16 no-sync rowwise using DeepEP V2 dispatch/combine
```

Rowwise FP8 and TBO should be second-phase work because they are coupled to
OLMo-specific autograd and lifetime behavior.

## Bottom Line

DeepEP is probably the better long-term transport abstraction if the NCCL Gin
dependency fits the target cluster. OLMo rowwise EP is currently the better
fit-for-purpose training implementation inside OLMo because it already handles
the exact rowwise capacity policy, PP-safe buffer lifetimes, rowwise FP8 expert
compute, and TBO-specific ordering.

So the recommendation is:

```text
Keep OLMo NVSHMEM rowwise EP as the correctness/performance baseline.
Prototype DeepEP V2 as an alternate BF16 rowwise backend.
Do not treat DeepEP as a drop-in replacement for OLMo rowwise FP8 or TBO.
```

## Main Files Read

OLMo:

- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
- `OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py`
- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`
- `dev_notes/expert_parallel/backends/nccl_vs_nvshmem.md`
- `dev_notes/expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
- `dev_notes/fp8/rowwise_ep/fused_autograd.md`
- `dev_notes/fp8/rowwise_ep/ep_no_tbo_assessment.md`

DeepEP:

- `DeepEP/README.md`
- `DeepEP/docs/legacy.md`
- `DeepEP/deep_ep/buffers/elastic.py`
- `DeepEP/deep_ep/buffers/legacy.py`
- `DeepEP/tests/elastic/test_ep.py`
- `DeepEP/csrc/kernels/elastic/dispatch.hpp`
- `DeepEP/csrc/kernels/elastic/combine.hpp`
