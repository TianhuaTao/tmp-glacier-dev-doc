# OLMo HybridEP-Style Wave EP Design

Date: 2026-06-19
Compressed: 2026-06-23

## Status

Historical design checkpoint. The OLMo-owned BF16 MegaMoE / `wave_mega`
megakernel path described below was removed from the live code after the June
2026 investigation concluded it was too large and risky to productionize now.

Current wave work should use:

- `rowwise_wave` for the Python-level expert-major rowwise wave backend;
- `deepep_v2_wave` in `wave_ep_moe_bench.py` for standalone DeepEP V2
  wave/overlap experiments.

The rest of this note is preserved as historical context for the abandoned
megakernel attempt. At the time of that experiment, the OLMo codebase had:

- `combined_forward_ep_wave` / `path="wave_mega"` as an experimental
  forward-only BF16 bring-up path under
  `torch.no_grad()`. For the standard shape (`EP=4`, 32 experts, 8 local
  experts/rank, `top_k=4`, `tokens/rank<=16384`, BF16 16-aligned
  hidden/intermediate), it calls the OLMo-owned standard EP peer-group
  megakernel over real symmetric peer workspaces. Unsupported shapes fail
  closed by default; the old rowwise-shell local-UMMA fallback is available
  only with `OLMO_EP_WAVE_ALLOW_ROWWISE_FALLBACK=1` for legacy debugging. It
  deliberately raises under grad-enabled execution until wave backward exists,
  and it is not the default training backend.
- `rowwise_bf16_mega_moe_forward_persistent` as a constrained CUDA BF16
  single-rank/local-expert forward body. It route-packs, runs local UMMA expert
  compute, scatters gathered top-k routes, and weighted-combines into
  caller-provided output buffers. CPU/unsupported cases and peer-window
  multi-rank transport remain fail-closed.
- `rowwise_bf16_mega_moe_local_umma_compute` as the production-named local
  packed-buffer compute surface used by the model-facing wave path. The `_debug`
  wrapper still returns metadata and padded intermediate buffers for bring-up.
- `rowwise_bf16_mega_moe_standard_ep_full_forward_megakernel` as the
  production-named standard-shape fused forward surface. It returns only
  `(gathered_out, out)` from the single-launch EP4/32-expert megakernel; the
  `_debug` wrapper remains the metadata/workspace inspection path.
- `rowwise_bf16_mega_moe_standard_ep_forward_persistent` as the caller-output
  version of the same standard-shape fused surface. It fills provided
  `gathered_out`/`out` tensors and hides the debug tuple layout from Python.
  It now launches directly into caller outputs and disables debug-only metadata
  arrays.
- `rowwise_bf16_mega_moe_standard_ep_workspace_config` and
  `rowwise_bf16_mega_moe_standard_ep_forward_persistent_workspace` as the
  reusable-workspace standard EP forward surface. The standalone
  `standard_ep_mega` benchmark preallocates scratch once and reuses it across
  measured iterations. The config exposes the source-route count and the
  DeepGEMM-style local receive-pool capacity separately, and the wrapper can
  run a rank-local owner mode where the caller rank computes only its 8 owned
  experts.
- `olmo_symm_mem.peer_base_ptrs(...)` as the OLMo symmetric-memory bridge from
  registered rank workspaces to a CUDA int64 peer-base table. The standard EP
  megakernel can already consume a rank workspace pointer table and a caller
  rank index. Each rank workspace now reserves a BF16 source-input window after
  the MegaMoE-style metadata region and a BF16 output-return window after that.
  The megakernel publishes local activations there, builds packed inputs through
  the rank workspace pointer table, writes expert outputs back to the source
  rank output window, and combines the caller rank from that window. The packed
  route array now encodes `(source_rank, token_topk_idx)`, so the pack/scatter
  path can address any rank workspace. The remaining distributed-forward gap is
  cross-rank synchronization plus destination-rank ownership/capacity.
- Optional cross-rank barrier hooks are compiled into the standard EP
  megakernel at the source-input publish, metadata/count publish, and
  output-return publish phases. The reusable-workspace wrapper remains
  fail-closed for barriers, while the peer-group wrapper enables those barriers
  with caller-provided symmetric peer workspace bases and rank-local expert
  ownership through normal per-rank CUDA launch. A separate
  `NVSHMEM_TEAM_WORLD` collective-launch entry point remains for the narrow
  EP=4 bootstrap-world diagnostic case.
- An OLMo-owned MegaMoE runtime skeleton under
  `olmo_core/kernels/cuda/olmo_bf16_mega_moe/`:
  - `barrier.cuh`: grid and generic cross-rank signal barriers;
  - `buffers.cuh`: BF16 input/top-k/L1/L2/combine runtime buffer layout;
  - `dispatch.cuh`: router top-k expert-id dispatch metadata builder;
  - `layout.cuh`: symmetric workspace and buffer layout;
  - `megakernel_plan.cuh`: UniEP-shaped F1/F2 SM-role and task-count plan;
  - `mma.cuh`: BF16 SM100 shared-memory and instruction descriptors;
  - `ptx.cuh`: OLMo-owned mbarrier, TMA, and TCGEN05 wrappers;
  - `runtime.cuh`: host launch metadata, pool sizing, wave sizing, and shared
    memory/runtime-buffer sizing;
  - `scheduler.cuh`: device-side L1/L2 expert-wave scheduler modeled on
    DeepGEMM MegaMoE;
  - `shared_storage.cuh`: dispatch/L1/L2/TMA/mbarrier shared-memory contract;
  - `tensor_map.cuh`: native CUDA `CUtensorMap` creation for BF16 TMA;
  - `forward.cuh`: BF16 forward tensor-contract validation and launch-problem
    construction.
- SM103a low-level primitive probes in the compiled extension:
  - BF16 `CUtensorMap` TMA load into shared memory;
  - SM100-family TMEM allocation/deallocation;
  - legal BF16/F32 UMMA descriptor construction for the standard
    128x128x64 BF16 scheduler/tile contract;
  - exact-parity 128x128x64 BF16 TMA -> UMMA -> TMEM -> global-output tile
    for W1-style K-major B layout (`A[M,K] @ B[N,K]^T`);
  - exact-parity 128x128x64 BF16 TMA -> UMMA -> TMEM -> global-output tile
    for W2-style MN-major B layout (`A[M,K] @ B[K,N]`).
- A separate experimental TMA/IBGDA rowwise transport contract under
  `olmo_core/kernels/cuda/olmo_bf16_tma_ibgda_ep/` plus Python layout planning
  under `olmo_core/nn/moe/v2/tma_ibgda/`:
  - 32-byte `RouteRecord`;
  - aligned per-rank peer windows;
  - BF16 payload window sizing;
  - send doorbells and receive completion counters;
  - device-side peer base-address table contract.
- Generic CUDA peer-window bring-up primitives:
  - route records/counts/offsets from rowwise `[N,K]` rank-row maps;
  - BF16 dispatch into `[ep_world_size, rank_capacity, hidden]` payload
    windows;
  - BF16 gather plus top-k weighted combine from payload windows;
  - parity against the TMA/IBGDA Python reference semantics.
  This backs the opt-in `path="rowwise_tma_ibgda"` backend; production guidance
  remains `path="rowwise_nvshmem"` until target-shape profiling justifies a
  switch.
- Rowwise EP as the correctness and performance baseline.
- A compiled F1/F2 forward plan for the standard shape:
  - F1: route dispatch + W1/up-gate GroupGEMM;
  - F2: W2/down GroupGEMM + weighted combine/reduce.
- BF16 CUDA debug forward bodies:
  - staged route-pack + W1 WMMA + SwiGLU + W2 WMMA + combine;
  - staged standard EP dispatch-pack + W1/up UMMA + W1/gate UMMA + SwiGLU +
    W2/down UMMA + combine, validated against the WMMA bridge with
    route-order normalization;
  - local single-launch route-pack/compute/combine megakernel;
  - standard EP4/32-expert dispatch metadata and workspace pack contracts;
  - standard EP dispatch-pack -> wave-compute -> combine bridge;
  - standard EP single-launch megakernel that performs dispatch metadata,
    global packing, BF16 wave compute, scatter, and weighted combine in one
    persistent CUDA launch using a rank workspace pointer table, exposed
    through production-named output-only and caller-output wrappers plus a
    debug metadata wrapper.
  - standard EP rank-local owner mode: it builds counts/offsets for the caller
    rank's 8 local experts, packs from encoded source-rank routes into
    local receive-pool scratch, computes with local or offset global weights,
    writes back through source-rank output windows, and matches the full
    32-expert standard EP path for a single-process rank-1 shard test.
  - a guarded standard EP peer-group wrapper that calls the same kernel through
    normal per-rank CUDA launch, requires caller-provided peer workspace bases,
    enables cross-rank barriers, requires rank-local expert ownership, and is
    now the model-facing standard-shape launch path. It enqueues an NVSHMEM
    bootstrap barrier before clearing per-rank workspace state, preventing
    repeated launches from racing against another rank's previous phase
    signals.
  - a guarded standard EP world-collective wrapper that calls the same kernel
    through `nvshmemx_collective_launch`, requires `NVSHMEM_TEAM_WORLD` size 4,
    requires caller-provided peer workspace bases, and enables cross-rank
    barriers plus rank-local expert ownership. It has a 4-rank correctness test
    that routes each source rank to every destination-rank expert shard and
    checks caller outputs against a Torch BF16 reference.
  - a `standard_ep_mega_peer_group` benchmark mode in `wave_ep_moe_bench.py`
    for the direct peer-group path. It is kernel-only, requires 4 ranks, uses
    real OLMo symmetric peer workspaces, and matches the model-facing launch
    style.
  - a `standard_ep_mega_collective` benchmark mode in `wave_ep_moe_bench.py`
    for the EP4/world4 collective-launch diagnostic path.
  - peer-workspace pointer-map dispatch metadata debug path, so the metadata
    builder no longer depends only on contiguous simulated rank workspaces.
  - local-expert BF16 UMMA compute bridge for the real `apply_ep()` local-weight
    layout, exposed through a production-named packed-output wrapper, validated
    against a Torch reference and in a 2-rank model-forward wave-vs-rowwise
    parity test.
  - constrained persistent-symbol local forward validated against a Torch BF16
    reference for caller-provided `gathered_out` and `out` buffers.
  - generic peer-window route metadata and BF16 dispatch/combine primitives
    validated against the TMA/IBGDA reference.
- No active `wave_scaffold`, `hybrid_wave_ipc`, scalar BF16 reference-Mega path,
  standalone staged BF16 grouped-mm path, in-tree DeepGEMM runtime dependency,
  or external DeepEP dependency.

The current wave entry point must not silently fall back to a staged Python
pipeline or staged grouped-mm path. It now fails closed unless the standard
peer-group megakernel is available, except for an explicit legacy debug env
flag. Training remains fail-closed. The persistent CUDA production symbol can
execute constrained single-rank local forward, and the standard-shape
single-launch fused forward has production-named output-only, caller-output,
reusable-workspace, peer-group, and world-collective wrappers. True distributed
forward now has real per-rank symmetric allocations, direct peer workspace
pointers, rank-local expert ownership, and in-kernel cross-rank barriers. The
remaining forward gaps are production TMA/UMMA scheduler integration around the
tile body, standard-shape correctness/throughput validation on an uncontended
4-GPU run, and broader shape/subgroup coverage.

After the 2026-06-23 environment reboot, the first production-shaped BF16 tile
mainloop is wired into a staged standard-EP bridge. It performs swizzled BF16
TMA loads, four 16-wide BF16 UMMA K-steps, FP32 TMEM accumulation, and a
128-thread TMEM epilogue readback for W1/up, W1/gate, and W2/down. It is not
yet wired into the persistent wave scheduler. The model-facing forward-only
path now exercises the standard EP peer-group megakernel for the standard
shape, while non-standard legacy fallback is explicit and debug-only.

## Goal

Build a production BF16 training backend that combines:

- **HybridEP-style communication:** route-aware, topology-aware dispatch/combine
  using low-level GPU-side transport rather than generic all-to-all.
- **UniEP-shaped training decomposition:** forward is two megakernels
  (`dispatch+W1`, then `W2+combine`), and backward mirrors that with dgrad
  megakernels plus separate WGrad first.
- **MegaMoE-style low-level mechanics:** persistent task scheduling, BF16
  tensor-core tiles, TMA-oriented metadata, and same-batch communication/compute
  overlap inside CUDA.
- **OLMo ownership:** no direct import or dependency on external DeepEP kernels.

The target is CUDA-owned MoE megakernels for forward and backward, starting
with BF16 and leaving MXFP8/FP8 for a later milestone.

## Non-Goals

Milestone 1 should not support:

- MXFP8/FP8 training.
- TBO.
- External DeepEP/DeepGEMM runtime dependencies.
- Python-level wave pipelining.
- A staged dispatch/grouped-mm/combine control backend.
- Multi-node IBGDA/RDMA, unless intra-node NVLink is already correct and profiled.

## Baseline

OLMo rowwise EP is the reference implementation:

```text
router
  -> fixed route metadata and rank capacity
  -> rowwise NVSHMEM dispatch
  -> local grouped expert MLP
  -> rowwise weighted combine
```

It is training-correct, integrated with OLMo capacity/drop policy, and already
has parity coverage. Its weakness is that communication and compute are separate
regions with limited same-batch overlap.

## Architecture Target

The production path should expose one OLMo block-level API through
`ExpertParallelConfig`:

```python
ExpertParallelConfig(
    path=ExpertParallelPath.wave_mega,
    wave_use_bf16_persistent_mega_forward=True,
)
```

Internally, the fused kernel should own:

```text
route metadata
  -> F1 megakernel: pull/dispatch + W1 GEMM: x @ w_up_gate
  -> SwiGLU
  -> F2 megakernel: W2 GEMM: hidden @ w_down + weighted combine / return
```

Backward must be designed as a first-class path, not bolted onto a forward-only
kernel. It needs gradients for:

- input activations,
- router probabilities,
- `w_up_gate`,
- `w_down`,
- optional shared expert overlap boundaries.

## Transport Direction

The final hot path should move payloads from OLMo-owned kernels, not from generic
NCCL all-to-all or NVSHMEM rowwise calls.

Bring-up order:

1. **Intra-node peer-visible windows.**
   Start with vectorized global load/store between registered GPU windows.

2. **TMA NVLink path.**
   Add TMA once addressing, route metadata, and queue semantics are correct.

3. **F1/F2 persistent scheduler.**
   Keep CTAs resident and assign roles for dispatch, finalize, W1 GEMM,
   W2 GEMM, combine-scatter, combine-reduce, and completion signaling.

4. **Backward.**
   Implement fused backward waves, or a deliberately staged CUDA-only backward
   that still avoids Python pipelining and host synchronization.

5. **IBGDA/RDMA.**
   Add multi-node device-initiated transport after the intra-node design proves
   correctness and speed.

## Scheduler Shape

Use a small number of expert waves, usually on the order of local experts or
expert groups, not thousands of Python slices.

For the standard EP4, 32-expert, top-k 4 OLMoE-style shape, expected wave
counts should be on the order of the local expert groups, not thousands of
Python slices.

Scheduling should be an in-kernel property:

```text
wave_id
  -> kernel kind: F1 or F2
  -> source rank/channel
  -> local expert tile
  -> token/capacity tile
  -> GEMM tile
  -> combine tile
```

## Memory Model

The kernel needs stable, preallocated workspaces:

- route metadata: destination rank, local expert, source row, destination row,
  probability, validity/drop mask;
- input windows;
- intermediate activation tiles;
- output/combine windows;
- completion counters/signals;
- optional diagnostic counters.

Host-visible synchronization is not allowed in the profiled hot path. Any
required initialization or memory registration should happen in prewarm/setup.

## Correctness Plan

Use rowwise EP and no-EP as baselines.

Minimum tests:

- block config guards:
  - wave requires rowwise EP metadata,
  - persistent target requires wave,
  - wave rejects TBO;
- forward-only wave-vs-rowwise parity for the model-facing path;
- constrained persistent-symbol local forward parity against a Torch BF16
  reference;
- fail-closed training/backward behavior until wave backward exists;
- fail-closed training/backward behavior and explicit debug-only rowwise-shell
  fallback for unsupported forward shapes;
- source audit for no explicit `cudaDeviceSynchronize`, `cudaStreamSynchronize`,
  `torch.cuda.synchronize`, or `cuda.synchronize`;
- source audit for no DeepEP runtime imports/dependencies;
- forward parity against no-EP for small BF16 shapes once the fused forward lands;
- backward parity for input gradients, router probability gradients, and expert
  weight gradients;
- top-k 4 standard-shape and shared-expert coverage;
- multi-rank EP coverage.

## Benchmark Plan

Benchmark rowwise first, then the standard EP peer-group path. The current BF16
debug megakernel is useful for correctness and runtime-shape bring-up; final
throughput comparisons should wait for the production TMA/UMMA scheduler body.

## Standard Shape

Use this shape for wave EP kernel benchmarks from now on:

```text
tokens/rank = 8192 * 2 = 16384
hidden = 4096
intermediate = 4096
total experts = 32
top_k = 4
EP = 4
```

For distributed benchmarks, EP=4 means `torchrun --nproc-per-node=4` unless the
launcher is explicitly testing a different topology. For standalone single-GPU
kernel tests, use the same tensor shape and record `ep_size=4` as the standard
label; peer-window transport will make the EP dimension active later.

## Debug Forward Checkpoint

As of 2026-06-23, the CUDA debug path validates the following contracts:

- standard scheduler metadata for EP4/32 experts/top-k 4;
- standard dispatch metadata: per-rank local expert counts, ready counts, and
  source token/top-k records;
- peer workspace pointer-map metadata produces the same result as the contiguous
  workspace simulation;
- generic peer-window route records/counts/offsets and BF16 payload-window
  dispatch/combine match the TMA/IBGDA Python reference;
- workspace-to-packed-input bridge in global expert order;
- BF16 WMMA W1, SwiGLU, W2, scatter, and top-k weighted combine;
- standalone SM100 BF16 TMA/UMMA tile bodies for W1 K-major B and W2 MN-major
  B layouts, both exact-parity against `torch` for structured BF16 inputs;
- a single-launch standard-EP debug megakernel that matches the dispatch bridge;
- the single-launch standard-EP debug megakernel uses the same rank workspace
  pointer-map addressing contract as the peer metadata path;
- no DeepEP runtime dependency and no explicit host/device synchronize calls in
  the audited hot-path files.

The debug single-launch path can still simulate all 32 global experts in one
process for contract validation. The peer-group path runs rank-local experts
against actual remote workspace/input/output windows.

Latest focused checkpoint: the production-named standard EP fused forward
wrappers return/fill the same `(gathered_out, out)` tensors as the debug
megakernel, and the caller-output wrapper launches directly into caller output
buffers with debug-only metadata arrays disabled; generic peer-window route
metadata and BF16 dispatch/combine match the TMA/IBGDA Python reference; the
persistent production symbol's constrained local CUDA forward matches a Torch
BF16 reference; local UMMA compute matches Torch reference; the standard EP
UMMA bridge matches the WMMA bridge; the standard EP peer-group wrapper is now
the model-facing standard-shape forward path; and the no-DeepEP/no-host-sync
source audits pass.

Latest verification after the peer-group pre-clear barrier:

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5 PYTHONPATH=src OLMO_USE_OWN_SYMM_MEM=1 \
  timeout -k 30s 360s pytest -q \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_bf16_standard_ep_peer_group_forward_matches_torch \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_standard_peer_group_forward_matches_rowwise_forward \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_cuda_synchronization_calls \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_deepep_runtime_dependency
```

Result: `4 passed`.

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5 PYTHONPATH=src OLMO_USE_OWN_SYMM_MEM=1 \
  timeout -k 30s 180s torchrun --standalone --nproc-per-node=4 \
  src/scripts/train/wave_ep_moe_bench.py \
  --modes standard_ep_mega_peer_group \
  --tokens 16 \
  --dtype bf16 \
  --d-model 16 \
  --hidden-size 16 \
  --num-experts 32 \
  --top-k 4 \
  --pass-type forward \
  --no-shared-expert \
  --warmup 1 \
  --iters 1
```

Result: completed, `ms/iter(max_rank)=1.103`. A medium repeated run with
`tokens=256`, `d_model=512`, `hidden=512`, `warmup=2`, `iters=3` hit a
5-minute timeout because the current peer-group megakernel still uses the
debug WMMA tile body. Full standard-shape throughput should wait for the
production TMA/UMMA scheduler body.

Continuation checkpoint on 2026-06-24:

```bash
PYTHONPATH=src python -m py_compile \
  src/olmo_core/nn/moe/v2/ep_wave.py \
  src/scripts/train/wave_ep_moe_bench.py \
  src/test/nn/moe/v2_block_no_sync_test.py
```

Result: passed.

```bash
PYTHONPATH=src pytest -q \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_cuda_synchronization_calls \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_deepep_runtime_dependency
```

Result: `2 passed`.

The 4-rank peer-group correctness/audit gate was rerun on GPUs 0-3:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src OLMO_USE_OWN_SYMM_MEM=1 \
  timeout -k 30s 360s pytest -q \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_bf16_standard_ep_peer_group_forward_matches_torch \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_standard_peer_group_forward_matches_rowwise_forward \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_cuda_synchronization_calls \
  src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_wave_has_no_deepep_runtime_dependency
```

Result: `4 passed`.

Tiny peer-group benchmark smokes also pass:

- `standard_ep_mega_peer_group`, `tokens=16`, `d_model=16`,
  `hidden=16`: `ms/iter(max_rank)=1.432`;
- model-facing `wave`, `tokens=8`, `d_model=16`, `hidden=16`,
  with the benchmark's deterministic EP-balanced wave router:
  `ms/iter(max_rank)=1.209`.

The model-facing tiny wave command with the benchmark's default uniform router
timed out at 180s before this router fix, because that route distribution can
leave destination expert shards empty for tiny shapes. `wave_ep_moe_bench.py`
now installs a deterministic EP-balanced router for `--modes wave` unless
`--random-routing` is requested. The next milestone remains a forward-only
standard-shape proof: the real peer-group `wave_mega` path should pass
correctness without fallback and then produce a clean profile showing a
plausible path to beating the rowwise EP4 forward baseline.

Standard-shape checkpoint on 2026-06-24:

- non-UMMA peer-group debug body:
  `standard_ep_mega_peer_group`, `tokens=16384`, `d_model=4096`,
  `hidden=4096`: `ms/iter(max_rank)=314766.688`;
- peer-group UMMA branch:
  `standard_ep_mega_peer_group_umma`, same shape:
  `ms/iter(max_rank)=3356.135`;
- model-facing `wave` after auto-selecting UMMA for 128-aligned shapes:
  same shape, `warmup=1`, `iters=2`:
  `ms/iter(max_rank)=3383.077`;
- warmed rowwise baseline in the same shell:
  same shape, `warmup=2`, `iters=3`:
  `ms/iter(max_rank)=7.471`.

This proves the model-facing path reaches the target shape and uses the faster
UMMA wrapper, but it also proves the current UMMA body is still a debug body.
The tile function launches one CTA per 128x128 tile and loops serially over the
full K dimension; the megakernel also still performs large debug clears/copies.
The next performance milestone is a production persistent TMA/UMMA scheduler
and tile body, not another Python-level pipeline or router tweak.

Follow-up cleanup on 2026-06-24 removed some debug hygiene from the UMMA
measurement path:

- skip large full-buffer data clears in the UMMA megakernel path;
- skip pre-TMA shared-memory tile clears when the K/N tile is full, while
  preserving partial-tile clears and post-TMA row-tail masking.

Validation:

- extension rebuild passed;
- small peer-group UMMA-vs-WMMA parity still had `max_abs=0`;
- source audits still passed.

Updated standard-shape numbers:

- kernel-only `standard_ep_mega_peer_group_umma`, `warmup=1`, `iters=2`:
  `ms/iter(max_rank)=2575.939`;
- model-facing `wave`, `warmup=1`, `iters=2`:
  `ms/iter(max_rank)=2606.071`.

This confirms the clear-skip work removes real overhead but does not change the
next bottleneck: the UMMA tile body still serializes the full K loop inside one
CTA per 128x128 output tile.

Primary command shape:

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=4 \
  src/scripts/train/wave_ep_moe_bench.py \
  --tokens 16384 \
  --modes rowwise \
  --dtype bf16 \
  --d-model 4096 \
  --hidden-size 4096 \
  --num-experts 32 \
  --top-k 4
```

Kernel-only direct peer-group standard EP command shape:

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=4 \
  src/scripts/train/wave_ep_moe_bench.py \
  --modes standard_ep_mega_peer_group \
  --pass-type forward \
  --tokens 16384 \
  --dtype bf16 \
  --d-model 4096 \
  --hidden-size 4096 \
  --num-experts 32 \
  --top-k 4 \
  --warmup 2 \
  --iters 5 \
  --no-shared-expert
```

Nsight capture:

```bash
PYTHONPATH=src nsys profile -t cuda,nvtx,osrt \
  --force-overwrite=true \
  -o wave_ep_moe_rowwise_ep4 \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  torchrun --standalone --nproc-per-node=4 \
    src/scripts/train/wave_ep_moe_bench.py \
    --tokens 16384 \
    --modes rowwise \
    --warmup 2 \
    --iters 5 \
    --profile
```

The benchmark should keep warmup outside capture and avoid per-iteration device
synchronization in the measured loop.

## Direct MegaMoE Runtime Adaptation

The active kernel work uses UniEP's two-megakernel training shape and
DeepGEMM MegaMoE's runtime mechanics rather than a staged grouped-mm baseline.

Current OLMo-owned files:

- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/layout.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/barrier.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/buffers.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/dispatch.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/mma.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/megakernel_plan.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/ptx.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/runtime.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/scheduler.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/shared_storage.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/tensor_map.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_bf16_mega_moe/forward.cuh`

This mirrors the DeepGEMM structure at the contract level:

- workspace layout for barriers, expert counts, source token/top-k metadata,
  and combine metadata;
- generic device barrier helpers for grid sync and cross-rank signals;
- BF16 runtime buffers for registered input, route metadata, L1 pool, L1
  weights, L2 pool, and top-k combine slots;
- dispatch metadata helpers that read route expert ids, count tokens, publish
  offsets, and write source token/top-k records;
- BF16 SM100 descriptor helpers for K-major shared-memory descriptors and
  BF16/F32 TCGEN05 instruction descriptors;
- OLMo-owned PTX wrappers for mbarriers, TMA load/store, and TCGEN05 BF16 MMA;
- host launch config for `block_m`, `block_n`, `block_k`, `store_block_m`,
  expert waves, pool capacity, workspace bytes, runtime-buffer bytes, total
  symmetric bytes, stage count, shared-memory bytes, role thread counts, and
  pull size;
- F1/F2 plan metadata for dispatch-route tasks, finalize-expert tasks, W1 GEMM
  tiles, W2 GEMM tiles, combine-scatter tasks, combine-reduce tasks, and
  SM-role budgets;
- device scheduler that processes local experts in waves and alternates
  Linear1 then Linear2 blocks per wave;
- static shared-memory storage for dispatch counters/buffers, BF16 L1/L2
  staging, TMA stages, and mbarriers;
- native CUDA BF16 tensor-map descriptors for source/output/expert-weight TMA;
- BF16 forward problem validation for OLMo routed expert tensors, including
  explicit `route_expert_indices` top-k metadata.

The debug F1/F2 BF16 WMMA bodies now exist, including a single-launch
standard-EP debug megakernel. The production wave entry point should still fail
closed until real IBGDA/RDMA queueing, production BF16 TMA/UMMA tiling,
backward, and model integration are ready; it should not fall back to a staged
grouped-mm path.

Validation on 2026-06-23:

- `symm_mem_vdev2d` CUDA extension builds with the OLMo-owned MegaMoE barrier,
  buffer, dispatch, layout, megakernel-plan, MMA, PTX, runtime, scheduler,
  shared-storage, tensor-map, and forward headers included.
- Standard EP4 config check passes for
  `tokens=16384, hidden=4096, intermediate=4096, total_experts=32, top_k=4`,
  yielding `num_expert_waves=8` for `num_local_experts=8`, `32768` W1 tile
  tasks, and `16384` W2 tile tasks.
- Tiny CUDA BF16 contract checks cover descriptor construction, standard
  dispatch metadata, peer workspace pointer-map metadata, packed inputs, the
  dispatch-to-forward bridge, and the single-launch debug megakernel.
- Fail-closed persistent forward symbol and no-sync source audit pass.

## Removed Paths

These paths are retired and should not be reintroduced as production shortcuts:

- `wave_scaffold`: staged dispatch/grouped-mm/combine path.
- `hybrid_wave_ipc`: staged IPC transport experiment.
- scalar BF16 reference-Mega kernel path.
- vendored DeepGEMM FP8/FP4 MegaMoE path.
- standalone staged BF16 grouped-mm MegaMoE path.

They were useful for learning and profiling, but the production direction is
OLMo-owned BF16 forward/backward CUDA megakernels.

## Implementation Phases

1. **Interface and guards.**
   Keep `combined_forward_ep_wave` forward-only under `torch.no_grad()` and
   fail-closed for training/backward. Keep the persistent CUDA production symbol
   callable only for constrained local forward until peer-window transport,
   persistent scheduling, and backward are implemented.

2. **Workspace and route metadata.**
   Define the exact CUDA structs, alignment, capacity, and lifetime rules.

3. **F1 BF16 megakernel body.**
   Implement route dispatch/finalize plus W1/up-gate BF16 tensor-core tiles
   using the OLMo-owned layout, plan, scheduler, and TMA descriptors.

4. **F2 BF16 megakernel body.**
   Implement W2/down BF16 tensor-core tiles plus combine-scatter/reduce.

5. **Forward benchmarking.**
   Compare against rowwise on s003-like shapes. If slower, profile kernel role
   balance, memory movement, occupancy, and GEMM tile utilization before wiring
   into the model as a default.

6. **BF16 backward.**
   Add training backward in the same shape:
   dispatch(dy)+W2^T dgrad, SwiGLU backward, W1^T dgrad+combine(dx), with
   WGrad1/WGrad2 separate first.

7. **Model integration.**
   Wire into `OLMoE3-dev-260614-s003.py` only after benchmark evidence shows
   improvement or the profile clearly identifies the next bottleneck.

8. **TMA and IBGDA/RDMA.**
   Add lower-level transport optimizations after the intra-node CUDA design is
   stable.

9. **MXFP8/FP8.**
   Add quantized training support after BF16 forward/backward is correct.

## Open Questions

- Exact persistent CTA role split and SM budget.
- Whether the persistent BF16 GEMM implementation should directly port the
  DeepGEMM SM100 BF16 UMMA skeleton or use a smaller OLMo-owned CUTE kernel.
- Best representation for route metadata to support both random assignment and
  future rank-dedup.
- How to handle router probability gradients without storing excessive
  per-route activations.
- Whether shared expert overlap belongs inside the same kernel boundary or as a
  separate stream-level overlap contract.

## Bottom Line

The next EP implementation should be close to MegaMoE in structure and close to
HybridEP in communication philosophy, but owned by OLMo and training-first:

```text
BF16 first
two CUDA forward megakernels, mirrored by backward dgrad megakernels
forward and backward
rowwise/no-EP correctness baselines
no external DeepEP dependency
no Python wave pipelining
```

## 2026-06-28 DeepEP V2 Wave Evidence

The DeepEP V2/Gin wave experiment is a useful external-reference probe for this
design. It confirms that stream-level wave pipelining can produce real overlap,
but also shows why that is not enough for the production OLMo-owned path.

Experiment summary:

```text
backend: DeepEP V2 ElasticBuffer / Gin
shape:   EP=16, experts=128, top_k=8,
         tokens/rank=16384, d=8192, hidden=8192,
         BF16 forward_backward, weighting=swiglu
wave:    4 waves, expand_static, overlap enabled
```

SM sweep results:

```text
SM   no-wave ms/iter   wave ms/iter
4    223.644           241.820
6    194.843           200.943
16   164.972           181.638
32   155.014           172.792
64   155.632           171.959
```

The current nodes expose mostly ConnectX-8-class 800 Gb/s HCAs in the selected
HCA list, with some ConnectX-7-class devices also present. DeepEP README's
published SM guidance is therefore a useful anchor, but not an exact target:
the closest documented topology is `EP 8 x 2`, while our hardware and workload
are CX-8-heavy, BF16, 8192 hidden, and fwd+bwd.

The important result is not the exact best SM count. It is that the wave path is
slower at every matched SM point. Nsight Systems summaries show the wave profile
spends materially more aggregate time in grouped GEMM families than no-wave.
That likely comes from both:

- splitting each expert GEMM phase into four smaller wave GEMMs;
- running DeepEP dispatch/combine/copy/reduce epilogue kernels concurrently
  with tensor-core GEMMs as independent CUDA kernels.

This reinforces the design rule already stated in this note: production wave EP
should not be a Python- or stream-scheduled sequence of independent kernels.
Useful overlap probably requires megakernel or persistent-kernel control over:

- SM role partitioning;
- queue/progress ownership;
- dispatch/compute/combine buffer lifetimes;
- when copy/reduce epilogues are allowed to run relative to GEMM tiles.

The DeepEP experiment should remain as a benchmark/reference path, but the
OLMo-owned production direction still points toward fused F1/F2-style kernels
with explicit resource scheduling rather than naive stream overlap.
