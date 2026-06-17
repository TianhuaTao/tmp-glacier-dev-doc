# DeepEP, DeepGEMM Mega MoE, And OLMo Rowwise EP

Date: 2026-06-16

## Scope

This note consolidates the June 16 discussion comparing:

- OLMo-core rowwise EP no-sync dispatch/combine
- DeepEP V1 and V2 EP dispatch/combine
- DeepGEMM Mega MoE wave scheduling
- possible OLMo-native wave and rank-dedup designs

Repositories inspected:

```text
/workspace/OLMo-core
/workspace/ref/DeepEP
/workspace/ref/DeepGEMM
```

Versions inspected:

```text
OLMo-core: cc9a3e35d8553daf29146d550b519d1102166e8a
DeepEP:    af9a0403188392824fc3057452822235873e0612
DeepGEMM:  88965b078186ee7510ab9fc4f1d5ebc19adfa8d1
```

Related notes:

- `expert_parallel/backends/olmo_rowwise_ep_vs_deepep.md`
- `expert_parallel/backends/nccl_vs_nvshmem.md`
- `expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
- `fp8/rowwise_ep/fused_autograd.md`

## Executive Summary

DeepEP and DeepGEMM solve different layers of the stack.

```text
DeepEP:
  reusable EP communication library
  dispatch/combine APIs, route metadata handles, overlap events

DeepGEMM Mega MoE:
  specialized fused MoE forward kernel
  internal EP-style dispatch + L1 GEMM + SwiGLU + L2 GEMM + combine

OLMo rowwise EP:
  model-integrated training runtime
  routing policy + direct rowwise comm + expert compute + autograd/lifetimes
```

The most important distinction from the discussion:

```text
DeepGEMM Mega MoE does not call DeepEP in the fused runtime path.
```

DeepGEMM has its own symmetric-memory communication inside
`fp8_fp4_mega_moe`. DeepEP appears in DeepGEMM tests as a baseline, but the
Mega MoE implementation owns dispatch, pull, GEMM, epilogue, combine-send, and
final combine-reduce itself.

OLMo is a good starting point for an OLMo-native wave experiment because it
already owns rowwise route maps, symmetric-memory buffers, leases, and the
fused rowwise FP8 autograd region. It is not close to DeepGEMM Mega MoE yet:
Mega MoE's real advantage comes from a persistent single kernel with in-kernel
wave scheduling, per-block arrival counters, and GEMM epilogue communication.

## OLMo Rowwise Baseline

OLMo rowwise EP builds explicit route maps:

```text
dst_ranks: [num_tokens, top_k]
dst_rows:  [num_tokens, top_k]
```

The normal forward shape is:

```text
router counts
  -> tail-capacity policy
  -> allowed splits / keep matrix
  -> dst_ranks, dst_rows
  -> rowwise dispatch
  -> local expert grouped GEMMs
  -> rowwise weighted combine
```

Transport direction in current OLMo rowwise:

| Logical operation | Current OLMo rowwise transport |
| --- | --- |
| dispatch forward | source rank PUTs rows to expert-owner rank |
| combine forward | source token rank GETs expert-output rows back |
| combine backward | source token rank PUTs weighted grad rows back |
| dispatch backward | source token rank GETs grad rows back |

Important code anchors:

- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py`
  - `build_rowwise_route_maps()`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
  - route maps, padded local-expert offsets, dispatch, expert compute, combine
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
  - `_DispatchRowwiseAutograd`
  - `_RowwiseCombineWeightedAutograd`
  - `_DispatchRowwiseFP8Autograd`
  - `_RowwiseCombineWeightedFP8Autograd`
  - `_RowwiseFP8DispatchExpertsCombineAutograd`
- `OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py`
  - `rowwise_dispatch_put()`
  - `rowwise_combine_get()`
  - scaled FP8 wrappers

The fused FP8 autograd path is especially relevant. It already owns:

```text
dispatch -> up/gate grouped-mm -> SwiGLU -> down grouped-mm -> combine
```

That makes it the best OLMo-side starting point for future wave experiments,
not the current TBO path. TBO overlaps larger block/lane stages, while
DeepGEMM waves are an in-kernel expert/GEMM scheduling mechanism.

## DeepEP V1 And V2

DeepEP V2 is an EP communication library built around `ElasticBuffer`.
It exposes `dispatch()` and `combine()` and returns an `EPHandle` containing
route metadata for the matching reverse operation.

The inspected DeepEP generations:

| Generation | Main model |
| --- | --- |
| DeepEP V1 / legacy | NVSHMEM-based normal and low-latency kernels |
| DeepEP V2 / current | `ElasticBuffer`, JIT kernels, NCCL Gin backend |

Current DeepEP V2 does not require the caller to do an external permute before
and after all-to-all. The public API accepts token tensors and top-k metadata.
However, DeepEP still owns an internal slot/layout/copy pipeline. It is closer
to OLMo's non-rowwise packed all-to-all model than to OLMo rowwise direct
placement, because tokens are placed into DeepEP communication/output layouts
rather than directly into OLMo's final rank-major expert buffers.

That means:

```text
OLMo rowwise:
  route row -> final expert row
  no dense rank-chunk pack/unpack

DeepEP normal:
  route token -> DeepEP slots/metadata/output layout
  no external permute, but still internal layout/packing/copy work
```

Both DeepEP V1 and V2 have packing/layout overhead in this broad sense. The
substrate differs:

- V1 uses NVSHMEM-style communication.
- V2 uses NCCL Gin and JIT kernels.

## NCCL Gin And Rowwise OLMo

NCCL Gin is not inherently a dense chunk all-to-all. DeepEP V2 uses Gin in a
token/slot-granular EP path, not merely as a toy example. The dispatch kernel
has per-token/per-destination slot logic, rank deduplication, and Gin puts into
DeepEP buffers.

But this does not mean OLMo can switch to DeepEP's public API and preserve
OLMo's current "write the exact final row" behavior.

To preserve OLMo's pack-overhead-free rowwise property on NCCL/Gin, OLMo would
need a custom backend that performs device-side RMA directly against OLMo's
rowwise destination buffers:

```text
source token row + dst_rank + dst_row
  -> Gin/RMA write/read directly into OLMo rank-major expert row
```

Standard collectives would require packing. DeepEP's public dispatch/combine
API would also route through DeepEP's internal layout. A custom Gin backend
could plausibly keep the rowwise property, but it would be a backend project,
not a wrapper change.

## DeepEP Rank Dedup

DeepEP can reduce dispatch traffic by deduplicating destination ranks. If a
token's top-k experts include multiple experts on the same destination rank,
DeepEP can send the token payload once to that rank and let metadata/epilogue
account for the multiple expert routes.

OLMo rowwise currently sends one row per valid route:

```text
traffic per token ~= top_k rows
```

DeepEP non-expanded dispatch can be closer to:

```text
traffic per token ~= unique destination ranks among top_k experts
```

For uniformly random top-k expert choices without replacement:

```text
E = total experts
L = local experts per EP rank
R = E / L
K = top_k

expected_unique_ranks =
  R * (1 - C(E - L, K) / C(E, K))

dedup_saving =
  1 - expected_unique_ranks / K
```

Example for `E=64`, `K=8`:

| Local experts per rank | EP ranks | Expected dedup traffic saving |
| --- | ---: | ---: |
| 2 | 32 | about 5.6% |
| 4 | 16 | about 15.6% |
| 8 | 8 | about 32.1% |
| 16 | 4 | about 54.3% |

This is only a random-routing estimate. Real router distributions, locality,
capacity drops, and load balancing can change the actual number. Still, it
captures the key intuition from the discussion:

```text
If each rank owns few local experts, top-k routes collide on the same rank less
often, so rank-level dedup buys less.
```

## OLMo Rank Dedup Possibility

OLMo could implement rank dedup, but the hard part is not only transport.

The simple dispatch-side sketch is:

```text
sender:
  for each token, group routes by destination rank
  send token payload once per destination rank
  send metadata for every expert route on that rank

receiver:
  receive/pull token payload into a staging slot
  use metadata to expand/write the token into each final expert row
```

This saves network traffic but not necessarily local memory traffic, because
OLMo's grouped expert GEMM currently expects contiguous per-expert input
segments. If a token routes to two experts on the same rank, those two experts
still need separate logical rows unless the GEMM itself learns an indirection
or broadcasted input layout.

So an OLMo dedup design needs:

- one payload slot per `(source token, destination rank)`
- one metadata entry per original expert route
- a local expansion or gather step into per-expert grouped-mm layout
- reverse metadata for combine/backward
- careful FP8 q/scale handling
- clear autograd lifetime ownership

DeepEP's answer is not a Python "hook" in the OLMo sense. It is a metadata
handle plus copy/epilogue contract. For OLMo, the equivalent would likely be a
new rowwise handle that records:

- dedup payload slots
- original source token/top-k slot
- destination expert/row
- route probability
- reverse combine mapping

Dispatch-only dedup is plausible. Full training dedup across combine,
backward, FP8, and TBO is a larger design.

## DeepGEMM Mega MoE Runtime

DeepGEMM Mega MoE is a separate implementation from DeepEP. The public entry is:

```text
deep_gemm.fp8_fp4_mega_moe(...)
```

Code anchors:

- `DeepGEMM/README.md`
  - Mega MoE description
- `DeepGEMM/deep_gemm/mega/__init__.py`
  - Python `SymmBuffer`
  - `get_symm_buffer_for_mega_moe()`
  - `fp8_fp4_mega_moe()`
- `DeepGEMM/csrc/apis/mega.hpp`
  - symmetric buffer layout
  - API checks
  - dispatch to SM100 kernel
- `DeepGEMM/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`
  - wave scheduler
- `DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh`
  - workspace, counters, metadata
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`
  - persistent fused kernel

Mega MoE is currently a specialized SM100 FP8xFP4 fused path. It is not a
general DeepEP replacement and is not an OLMo training/autograd drop-in.

## DeepGEMM Does Not Call DeepEP

For the fused Mega MoE path:

```text
DeepGEMM does not call deep_ep.ElasticBuffer.dispatch()
DeepGEMM does not call deep_ep.ElasticBuffer.combine()
```

DeepGEMM's Python wrapper calls its own extension:

```text
deep_gemm.fp8_fp4_mega_moe(...)
  -> _C.fp8_fp4_mega_moe(...)
  -> sm100_fp8_fp4_mega_moe(...)
```

DeepEP appears in `DeepGEMM/tests/test_mega_moe.py` as a baseline/reference
path:

```text
DeepEP dispatch
  -> standalone GEMMs
  -> DeepEP combine
```

The fused Mega MoE implementation reimplements the EP-style communication
internally using symmetric memory and NVLink/TMA operations.

## DeepGEMM Wave Meaning

In Mega MoE, a wave is a subset of local experts:

```text
wave 0: local experts [0, wave_size)
wave 1: local experts [wave_size, 2 * wave_size)
...
```

It is not:

```text
wave 0 = some tokens for all experts
```

It is also not a host-side launch loop:

```text
launch GEMM wave 0
launch GEMM wave 1
...
```

There is one mega-kernel launch. Inside that persistent kernel, each SM asks
the scheduler for the next GEMM tile. The scheduler state machine runs:

```text
for each expert wave:
  schedule all Linear1 tiles for experts in the wave
  schedule all Linear2 tiles for experts in the same wave
```

The wave size is a JIT heuristic. It estimates token load per expert and picks
enough experts per wave to keep SMs busy. When token load is very sparse, it may
process all local experts in one wave.

## DeepGEMM Weight Traffic

The wave design does not reload every local expert's weights once per wave.

Each local expert belongs to exactly one wave. If a rank owns 8 local experts
and the wave size is 2:

```text
wave 0: experts 0,1
wave 1: experts 2,3
wave 2: experts 4,5
wave 3: experts 6,7
```

Expert 0's weights are not processed again in waves 1, 2, or 3.

There is still normal GEMM weight traffic. For a given expert, the same weight
tile may be loaded for multiple M blocks, just as in regular tiled grouped
GEMM. That cost is not caused by waves; it is standard GEMM tiling behavior.

The actual wave risks are:

- wave too small, not enough tiles to occupy SMs
- many experts with tiny token counts, causing scheduling/barrier overhead to
  dominate
- implementing waves outside a persistent kernel, causing host launch and
  boundary sync overhead

DeepGEMM avoids the last problem by making waves an in-kernel scheduling unit.

## DeepGEMM Dispatch Direction

DeepGEMM Mega MoE dispatch is closer to OLMo's GET-style movement than OLMo's
dispatch-forward PUT.

The actual shape:

```text
1. source ranks write small route metadata to destination expert ranks
2. destination expert ranks pull token payloads from source ranks
3. pulled token payloads are stored in local expert token pools
```

So:

```text
metadata: small PUT-like writes
payload:  destination-side GET/pull
```

This differs from current OLMo dispatch forward:

```text
payload: source-side PUT into destination expert row
```

DeepGEMM uses the pull model because the destination rank owns the local expert
pool and can lay out tokens by expert while tracking per-block readiness.

## Metadata Sync Before Pull

DeepGEMM has a metadata/count exchange stage before payload pulling.

Rough order:

```text
1. Each rank scans local top-k routes.
2. It counts tokens per destination expert.
3. It writes source token/top-k metadata to destination expert ranks.
4. It publishes per-expert receive counts and receive-count sums.
5. It performs a grid sync and NVLink cross-rank barrier.
6. Destination ranks pull actual token rows into local expert pools.
```

This means payload pulling is not blind. Before pulling, each destination rank
knows:

```text
for each local expert:
  how many tokens it will receive
  which source rank/token/top-k slot each pool entry should pull
```

## How DeepGEMM Ensures Wave Tokens Match Wave Experts

DeepGEMM does not rely on a separate "wave 0 token stream."

It builds a local token pool partitioned by expert:

```text
local expert 0 pool blocks
local expert 1 pool blocks
...
local expert N pool blocks
```

The dispatch/pull code and the GEMM scheduler compute the same per-expert pool
offsets from the same per-expert token counts. Each pool block has an arrival
counter.

Guarantee chain:

```text
wave = local expert index range
expert index -> disjoint pool block range
pool block -> arrival counter
L1 GEMM tile waits for that counter
```

Tokens for later-wave experts may already be present, or may still be arriving,
but they live in different pool block ranges. Wave 0 GEMM only schedules blocks
for the first expert range.

## DeepGEMM Combine

DeepGEMM's L2 epilogue writes each expert output row back to the original
token rank's combine buffer:

```text
L2 BF16 epilogue
  -> read saved source metadata
  -> write output to remote combine_token_buffer[topk_slot][token]
```

This is a combine-send fused into the down-projection epilogue.

After the L2 epilogue writes are complete, the kernel performs an NVLink
barrier and then runs final combine-reduce:

```text
for each original token:
  load top-k slots from combine_token_buffer
  reduce/sum contributions
  write y[token]
```

So the precise description is:

```text
dispatch/pull, L1, activation, L2, and combine-send are fused/pipelined;
the final top-k reduction waits until combine writes are globally visible.
```

## Relation To DeepSeek Wave Description

The phrase "EP in waves" is best matched in the local code to DeepGEMM Mega MoE,
not to DeepEP's normal dispatch/combine API.

The observed implementation is:

```text
one persistent mega-kernel
  dispatch/count metadata warps
  payload pull warps
  GEMM TMA/MMA warps
  GEMM epilogue/combine-send warps
  final combine-reduce
```

It is not:

```text
DeepEP dispatch call for wave W
DeepGEMM call for wave W
DeepEP combine call for wave W
```

This matters for OLMo. A Python-level loop over expert waves would likely lose
much of the intended benefit to kernel-launch, stream, and barrier overhead.

## Is OLMo A Good Starting Point For Waves?

Yes, for research and an OLMo-native prototype.

No, not for a small patch that magically becomes Mega MoE.

OLMo already has:

- explicit rowwise route maps
- rank-major per-expert destination rows
- rowwise PUT/GET kernels
- symmetric-buffer ownership and leases
- FP8 q/scale expert compute integration
- a fused rowwise FP8 autograd region
- TBO stream/event infrastructure

OLMo is missing the Mega MoE kernel architecture:

- device-side per-expert/per-block arrival counters
- in-kernel expert-wave scheduler
- persistent combined dispatch/GEMM/combine kernel
- destination-side pull token pool
- down-GEMM epilogue combine-send
- final combine-reduce inside the same runtime
- SM100-style FP8xFP4/TMA/UMMA-specific implementation

The best OLMo starting point is likely:

```text
_RowwiseFP8DispatchExpertsCombineAutograd
```

because it already owns the whole routed expert region. TBO is useful
background, but it overlaps block/lane work at a coarser level and currently
does not support rowwise FP8.

## Possible OLMo Wave Ladder

A realistic staged path:

1. Prototype wave-shaped execution at a high level.

   Split local experts into waves and run dispatch/expert/ combine over slices
   to validate route metadata and correctness. Expect little or no speedup if
   this is implemented as separate Python/kernel launches.

2. Add per-expert/per-block readiness metadata.

   Current rowwise ops use operation-boundary barriers. A wave runtime needs
   block-level counters so GEMM can start on ready expert blocks while later
   payloads are still moving.

3. Decide PUT versus pull.

   OLMo's current dispatch forward is source PUT. DeepGEMM uses metadata PUT
   plus destination pull. A pull model makes it easier for the destination rank
   to own expert-pool layout and readiness counters, but it is a significant
   change to the current rowwise transport model.

4. Introduce a wave scheduler for local expert groups.

   The scheduler must issue all L1 blocks for an expert range, then L2 blocks
   for the same range, then proceed to the next expert range. It must choose
   wave size based on token load and available SMs.

5. Fuse combine-send into down projection.

   Current OLMo combine forward is source-side GET after expert output exists.
   DeepGEMM writes remote combine slots in the L2 epilogue. OLMo would need a
   custom down-GEMM epilogue or an extra kernel close enough to the producer to
   preserve overlap.

6. Only then attack backward/training completeness.

   Forward-only wave overlap is already hard. Full OLMo training must also
   preserve Wgrad input lifetimes, activation checkpointing, FP8 q/scales,
   route-prob gradients, PP high-water leases, and TBO interactions.

## Likely Better Paths

For the current OLMo training stack:

```text
OLMo rowwise remains the better integrated path.
```

It already handles capacity policy, autograd lifetimes, FP8 expert compute, PP,
and rowwise no-pack transport.

For standalone communication:

```text
DeepEP is the better maintained EP communication library.
```

It has stronger reusable dispatch/combine APIs, handle metadata, overlap
events, JIT kernels, and NCCL communicator integration.

For supported inference/forward-style Mega MoE on SM100:

```text
DeepGEMM Mega MoE is the most advanced fused wave implementation.
```

But it is specialized and not a drop-in replacement for OLMo training.

## Practical Recommendations

1. Keep OLMo rowwise NVSHMEM as the correctness/performance baseline.

2. Treat DeepEP as an alternate communication backend candidate, not as a full
   OLMo MoE replacement.

3. Treat DeepGEMM Mega MoE as the reference architecture for wave fusion, not as
   code that can be called directly from current OLMo training.

4. If pursuing traffic reduction first, prototype rank dedup independently of
   full wave fusion. It is conceptually smaller than a persistent Mega MoE
   kernel, especially for BF16 forward.

5. If pursuing wave overlap first, start from OLMo's fused rowwise FP8 autograd
   region and design a new kernel/runtime around per-expert token pools and
   arrival counters.

6. Avoid implementing "waves" as a Python loop of separate dispatch/GEMM/combine
   calls unless the goal is only correctness exploration. DeepGEMM's benefit
   comes from a single persistent kernel.

## Key Open Questions For OLMo

- Is the expected rank-dedup gain large enough for the target expert topology?
  If local experts per rank is only 2 or 4, the random-routing estimate suggests
  the gain may be modest.

- Is OLMo willing to change dispatch forward from payload PUT to metadata PUT +
  payload pull?

- Can OLMo grouped-mm support per-expert indirection, or will dedup always need
  local expansion into duplicated per-expert rows?

- Should the first wave prototype target BF16, current MXFP8, or a DeepGEMM-like
  FP8xFP4 layout? BF16 is simpler; MXFP8 matches OLMo; FP8xFP4 matches Mega MoE
  but not current OLMo.

- Is the target hardware SM100? DeepGEMM Mega MoE is heavily tied to SM100 TMA,
  UMMA, FP8/FP4, and symmetric memory behavior.

- How will backward be represented? OLMo's existing value is not just forward
  speed; it is the complete training lifetime/autograd contract.

## Source Anchors

OLMo:

- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
- `OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py`
- `OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu`

DeepEP:

- `DeepEP/README.md`
- `DeepEP/docs/legacy.md`
- `DeepEP/deep_ep/buffers/elastic.py`
- `DeepEP/deep_ep/include/deep_ep/impls/dispatch.cuh`
- `DeepEP/deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh`
- `DeepEP/deep_ep/include/deep_ep/impls/combine.cuh`
- `DeepEP/deep_ep/common/handle.cuh`

DeepGEMM:

- `DeepGEMM/README.md`
- `DeepGEMM/deep_gemm/mega/__init__.py`
- `DeepGEMM/csrc/apis/mega.hpp`
- `DeepGEMM/csrc/jit_kernels/heuristics/mega_moe.hpp`
- `DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`
- `DeepGEMM/tests/test_mega_moe.py`
