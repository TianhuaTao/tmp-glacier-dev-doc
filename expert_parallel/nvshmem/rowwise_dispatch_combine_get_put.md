# Rowwise Dispatch/Combine GET/PUT Kernel Stack

Date: 2026-05-12

## Status

Current reference. This note is a mental model for the rowwise EP no-sync
dispatch/combine kernels. It separates four levels that are easy to mix up:

```text
logical MoE operation
  -> Python autograd function
  -> Python C++/CUDA extension wrapper
  -> CUDA kernel using NVSHMEM GET/PUT primitives
```

Related notes:

- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`
- `dev_notes/expert_parallel/nvshmem/olmo_vs_torch_symmetric_memory.md`
- `dev_notes/fp8/rowwise_ep/fused_autograd.md`
- `dev_notes/expert_parallel/nvshmem/tbo_comm_stream_ordering.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`

## Short Answer

The words `dispatch` and `combine` describe logical MoE operations. The words
`PUT` and `GET` describe the one-sided NVSHMEM transport direction.

Those names cross in backward:

| Logical site | Transport used | Why |
| --- | --- | --- |
| Dispatch forward | PUT | The source token rank pushes each routed row to the expert-owner rank. |
| Combine forward | GET | The source token rank pulls its expert output rows back and reduces top-k routes locally. |
| Combine backward | PUT | The source token rank pushes weighted `grad_out` rows back to expert-output grad rows. |
| Dispatch backward | GET | The source token rank pulls route grads back and sums them into the original token grad. |

So seeing `rowwise_dispatch_put()` inside a combine backward is expected. It is
not a naming bug. It means "use the dispatch-style row push primitive to
implement the adjoint of combine."

## Route Map Model

The rowwise path uses route maps shaped `[N, K]`:

```text
N = source token rows on this rank
K = top-k routes per token
dst_ranks / src_ranks = peer rank inside the EP group
dst_rows / src_rows = row inside that peer's rank-major expert buffer
```

For dispatch, the route map is naturally called `dst_ranks/dst_rows`:

```text
local source_input[token_row]
  -> remote dispatch_out[dst_row] on dst_rank
```

For combine, the same logical routes are naturally called `src_ranks/src_rows`
because the local rank is now pulling from those expert-output rows:

```text
remote expert_out[src_row] on src_rank
  -> local gathered[token_row, top_k]
  -> local output[token_row]
```

Negative rank or row values mean a dropped/invalid route.

## Forward Data Flow

Forward dispatch:

```text
source rank owns token rows [N, D]
  -> rowwise_dispatch_put(...)
  -> expert-owner ranks receive rank-major rows [C, D]
  -> local routed expert compute
```

Forward combine:

```text
source rank knows which expert-output rows belong to its tokens
  -> rowwise_combine_get(...)
  -> gather [N, K, D]
  -> weighted local reduction with router probs
  -> output [N, D]
```

The design choice is deliberate:

- Dispatch is a natural PUT because the source rank has the token row and the
  destination row chosen by routing.
- Combine is a natural GET because the source rank owns the final token output
  and can reduce its top-k routes locally. A PUT-style combine would need remote
  ranks to update another rank's token output and would either need atomics or a
  separate route scratch/reduction protocol.

## Backward Data Flow

Backward is the transpose of the logical operations, not a replay of the same
transport directions.

Combine backward:

```text
grad_out[token_row]
  -> multiply by route prob
  -> rowwise_dispatch_put(...)
  -> expert-owner grad_expert_out[src_row]
```

Dispatch backward:

```text
expert-owner grad_dispatch[dst_row]
  -> rowwise_combine_get(...)
  -> gather route grads [N, K, D]
  -> sum top-k routes into grad_input [N, D]
```

That is the main naming trap:

```text
logical dispatch backward uses combine GET
logical combine backward uses dispatch PUT
```

## Python Autograd Level

Main file:

```text
OLMo-core/src/olmo_core/nn/moe/v2/comm.py
```

BF16 rowwise separate nodes:

| Python autograd node | Forward transport | Backward transport |
| --- | --- | --- |
| `_DispatchRowwiseAutograd` | `rowwise_dispatch_put` | `rowwise_combine_get` |
| `_RowwiseCombineWeightedAutograd` | `rowwise_combine_get` | `rowwise_dispatch_put` |

FP8 rowwise separate nodes:

| Python autograd node | Forward transport | Backward transport |
| --- | --- | --- |
| `_DispatchRowwiseFP8Autograd` | `rowwise_dispatch_put_scaled` | `rowwise_combine_get_scaled` |
| `_RowwiseCombineWeightedFP8Autograd` | `rowwise_combine_get_scaled` | `rowwise_dispatch_put_scaled` |

FP8 fused node:

```text
_RowwiseFP8DispatchExpertsCombineAutograd
```

This node hides the dispatch, expert compute, and combine region behind one
custom autograd boundary. It still uses the same underlying primitives:

```text
forward:
  rowwise_dispatch_put_scaled
  expert grouped-mm compute
  rowwise_combine_get_scaled

backward:
  combine backward via rowwise_dispatch_put_scaled
  expert dgrad/wgrad
  dispatch backward via rowwise_combine_get_scaled
```

The fused node exists mostly for FP8 buffer lifetime and activation-memory
control. It does not introduce a different communication model.

## Python Extension Wrapper Level

Main file:

```text
OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py
```

Important wrappers:

| Wrapper | Meaning |
| --- | --- |
| `rowwise_dispatch_put` | Direct row push. Optional `probs` uses a weighted PUT kernel. |
| `rowwise_dispatch_put_scaled` | Quantize high-precision rows to MXFP8 q/scales, then PUT q and scales separately. |
| `rowwise_combine_get` | GET remote BF16/half rows into `[N, K, D]`, then reduce locally. |
| `rowwise_combine_get_scaled` | GET FP8 q rows and scale rows separately, then dequantize/reduce locally. |
| `rowwise_gather_get` | One-to-one GET helper used by FP8 scaled combine. |
| `rowwise_combine_get_fused` | Available BF16/half extension path that GETs and reduces in one CUDA kernel; not the main path used by the current Python autograd wrappers. |

BF16 and FP8 differ here:

```text
BF16 dispatch:
  rowwise_dispatch_put(input, out, routes)

FP8 dispatch:
  q, scales = quantize_rows_to_mxfp8(input)
  rowwise_dispatch_put(q, out_q, routes, post_barrier=False)
  rowwise_dispatch_put(scales, out_scales, routes)

BF16 combine:
  rowwise_combine_get(expert_out, out, routes, probs)
    -> extension GETs [N, K, D]
    -> extension launches local reduce

FP8 combine:
  rowwise_combine_get_scaled(expert_q, expert_scales, out, routes, probs)
    -> rowwise_gather_get(q)
    -> rowwise_gather_get(scales)
    -> reduce_gathered_rows_from_mxfp8(...)
```

So `rowwise_combine_get_scaled` is a Python-level composite. It is not one
C++ extension call.

## C++ Binding Level

Main file:

```text
OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d.cpp
```

The pybind module exposes:

```text
rowwise_dispatch_put
rowwise_combine_get
rowwise_combine_get_fused
rowwise_gather_get
```

These functions validate shapes/dtypes/contiguity, look up the OLMo-owned
symmetric-memory group, select the current CUDA stream, and call into the CUDA
implementation.

The default barrier policy is:

```text
dispatch PUT:
  pre_barrier=False
  post_barrier=True

combine GET:
  pre_barrier=True
  post_barrier=False
```

TBO and lifetime-sensitive call sites can override this. In particular, combine
may need a post barrier when symmetric slots can be reused before every peer has
finished remote GETs.

## CUDA/NVSHMEM Level

Main file:

```text
OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu
```

The rowwise CUDA kernels are warp-oriented over routes:

| CUDA kernel | NVSHMEM primitive | Used for |
| --- | --- | --- |
| `dispatchRowsPut` | `nvshmemx_putmem_warp` | Unweighted row dispatch PUT. |
| `dispatchRowsPutWeighted` | `nvshmemx_putmem_warp` | Weighted row PUT, used when `probs` is passed. |
| `gatherRowsGet` | `nvshmemx_getmem_warp` | Gather remote rows into local route scratch. |
| `combineRowsReduceKernel` | none, local CUDA | Reduce gathered `[N, K, D]` into `[N, D]`. |
| `combineRowsGetKernel` | `nvshmemx_getmem_warp` | Optional fused BF16/half GET+reduce path. |

For a route id:

```text
route_id = token_row * top_k + k
```

`dispatchRowsPut` computes:

```text
src_row = route_id / top_k
peer = dst_ranks[route_id]
dst_row = dst_rows[route_id]

PUT local input[src_row] -> remote out[dst_row] on peer
```

`gatherRowsGet` computes:

```text
peer = src_ranks[route_id]
src_row = src_rows[route_id]

GET remote expert_out[src_row] on peer -> local gathered[route_id]
```

Invalid routes:

- PUT kernels skip negative rank/row routes.
- BF16 `rowwise_combine_get` uses `gatherRowsGet<true>`, which zero-fills
  invalid gathered rows before reduction.
- FP8 scaled combine masks invalid routes in Python before gather and passes a
  validity mask into the MXFP8 reduction.

## Legacy 1D No-Sync Is Different

The legacy no-sync 1D EP path uses:

```text
_DispatchVDevAutograd
_CombineVDevAutograd
torch.ops.symm_mem.all_to_all_vdev
```

That is not the rowwise GET/PUT kernel stack described here. It uses symmetric
memory too, but the mental model is an all-to-all-vdev payload exchange rather
than per-route row PUT/GET.

## Practical Reading Rule

When reading a trace or profile, first classify the name by level:

```text
Dispatch / combine
  logical MoE operation

rowwise_dispatch_put / rowwise_combine_get
  Python wrapper or C++ extension name

dispatchRowsPut / gatherRowsGet / combineRowsReduceKernel
  CUDA kernel name

nvshmemx_putmem_warp / nvshmemx_getmem_warp
  actual one-sided transport primitive
```

Then ask whether you are in forward or backward. That decides whether the
logical operation and transport direction should match or cross.

## Inter-Node Diagnostic: Regular Rowwise Combine GET

Date: 2026-06-24

On a 2-node / 16-GPU EP=16 smoke with 128 total experts, BF16 regular
rowwise forward can return from the Python MoE wrapper on all ranks while
leaving queued CUDA work that does not complete promptly at the next benchmark
synchronization point.

Observed tiny diagnostic shape:

```text
tokens/rank=512
d_model=6144
hidden=6144
num_experts=128
top_k=8
rowwise_nblocks=32
pass=forward
```

With `OLMO_ROWWISE_STAGE_DEBUG=1`, all ranks printed:

```text
rowwise:dispatch-exit
rowwise:experts-exit
rowwise:combine-exit
rowwise:exit
```

The run then failed to print `BENCH` before a 90s wrapper timeout. The next
benchmark step is a CUDA/event synchronization, so the pending work is queued
inside or after regular rowwise combine. The code path is:

```text
_RowwiseCombineWeightedAutograd.forward
  -> rowwise_combine_get
     -> gatherRowsGet<true>     # NVSHMEM GET into [N, K, D]
     -> combineRowsReduceKernel # local weighted reduce into [N, D]
```

This is different from the rowwise-wave forward path, which uses wave-local
combine PUT into route windows followed by a final reduce. The large
rowwise-wave forward run on the same two nodes completed cleanly at:

```text
tokens/rank=16384
d_model=6144
hidden=6144
num_experts=128
top_k=8
waves=4
rowwise_nblocks=32
host_ms/iter(max_rank)=52.178
```

Treat regular rowwise GET-combine over IB as unresolved until this queued-work
stall is explained. It is not evidence that the wave PUT-combine path is broken.

Follow-up A/B in the same environment:

- Added forward-only ablation `OLMO_MOE_ROWWISE_COMBINE_PUT=1` for regular
  rowwise BF16 no-wave. It reuses the source-side route maps, builds compact
  inverse route metadata with `num_waves=1`, runs `rowwise_combine_put`, and
  reduces the gathered route buffer locally.
- Local correctness with `test_v2_ep_no_sync_rowwise_matches_synced` passed
  with the ablation enabled.
- EP=16 / 128-expert / 512-token two-node smoke completed:

```text
host_ms/iter(max_rank)=5.175
```

- The identical command without `OLMO_MOE_ROWWISE_COMBINE_PUT=1` wedged again
  and produced no `BENCH` line before cleanup.
- EP=16 / 128-expert / 16k-token two-node regular rowwise with PUT-combine
  completed:

```text
tokens/rank=16384
d_model=6144
hidden=6144
top_k=8
rowwise_nblocks=32
host_ms/iter(max_rank)=55.012
```

This makes the regular-rowwise IB failure much narrower: dispatch, route build,
expert compute, and PUT-based combine all work. The unresolved failure is the
default regular forward combine GET path.

## Isolated NVSHMEM GET Smoke

Date: 2026-06-24

Added a standalone script that bypasses MoE routing/expert code and calls the
rowwise C++/CUDA wrappers directly:

```text
OLMo-core/src/scripts/train/debug/rowwise_nvshmem_get_smoke.py
```

Launcher for the 2-node environment:

```text
tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh
```

This script allocates one symmetric BF16 `expert_out`, fills it with a
rank-coded value, builds synthetic `src_ranks/src_rows`, and calls either:

```text
rowwise_gather_get
rowwise_combine_get
rowwise_combine_get_fused
```

It has peer patterns for separating same-PE, same-node, and cross-node access:

```text
self
local_node
remote_node
all_to_all
```

Results on the same 2-node / 16-GPU environment:

| Mode | Peer pattern | Result |
| --- | --- | --- |
| `gather_get` | `self` | pass, `host_ms/iter(max_rank)=0.393`, `max_err=0` |
| `gather_get` | single-node `all_to_all` on 8 GPUs | pass, `host_ms/iter(max_rank)=0.369`, `max_err=0` |
| `gather_get` | 2-node `local_node` | pass, `host_ms/iter(max_rank)=0.324`, `max_err=0` |
| `gather_get` | 2-node `remote_node` | timeout at `torch.cuda.synchronize()` after GET launch |
| `gather_get` | 2-node `remote_node`, `NVSHMEM_DISABLE_CUDA_VMM=1` | timeout at `torch.cuda.synchronize()` after GET launch |
| `combine_get` | 2-node `local_node` | pass, `host_ms/iter(max_rank)=0.319`, `max_err=0` |
| `combine_get` | 2-node `remote_node` | timeout at `torch.cuda.synchronize()` after GET launch |

Small reproduced shape:

```text
rows=16
expert_rows=32
dim=128
top_k=8
nblocks=4
warmup=1
iters=1
```

The debug markers show:

```text
after expert_out rendezvous
after route tensors
before rowwise_gather_get / before combine_get
after rowwise_gather_get launch / after combine_get launch
before post-warmup cuda synchronize
```

The timeout interrupts ranks inside:

```text
torch.cuda.synchronize()
```

Conclusion: this is a minimal NVSHMEM GET completion failure for cross-node
remote PEs in our rowwise kernels. It is not caused by MoE expert compute, route
construction, full-size buffers, or the regular rowwise Python component.
Intra-node/NVLink GET with the same 16-rank setup passes when routes stay inside
each node.

Potentially relevant NVSHMEM docs / public notes:

- NVSHMEM symmetric objects are addressed by symmetric address plus PE and are
  translated to the remote PE's corresponding object:
  https://docs.nvidia.com/nvshmem/api/using.html
- Collectives on a team must be called by all PEs in that team concurrently:
  https://docs.nvidia.com/nvshmem/api/gen/api/collectives.html
- RMA ordering/completion is controlled by the NVSHMEM fence/quiet family:
  https://docs.nvidia.com/nvshmem/api/gen/api/ordering.html
- TMA support keeps the same put/get APIs and is selected by policy/topology:
  https://docs.nvidia.com/nvshmem/api/tma.html
- NVIDIA forum thread notes a CUDA VMM workaround for one NVSHMEM symmetric-heap
  performance/behavior issue, but it did not fix this GET hang in our smoke:
  https://forums.developer.nvidia.com/t/potential-nvshmem-allocated-memory-performance-issue/275416
