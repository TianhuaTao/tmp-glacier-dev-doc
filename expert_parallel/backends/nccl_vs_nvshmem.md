# Expert Parallel Backend: NCCL vs NVSHMEM

Date: 2026-05-05

## Question

OLMo-core currently uses OLMo-owned NVSHMEM symmetric memory for the EP_MP
rowwise no-sync path. After looking at PP P2P, it is reasonable to ask whether
we chose the wrong substrate and should move EP back toward NCCL.

The short answer is:

```text
EP rowwise no-sync: keep NVSHMEM for now.
PP P2P: prefer NCCL one-sided RMA or NCCL device API work.
Future EP alternatives: benchmark NCCL, but do not migrate by assumption.
```

NVSHMEM is not a good universal replacement for NCCL process groups. It is
still a plausible specialized backend for EP rowwise movement because the
current EP topology is narrow and the communication pattern is custom.

## Current EP Shape

The current OLMo-owned symmetric-memory setup bootstraps NVSHMEM from the EP_MP
process group. For example:

```text
64 GPUs
EP_MP = 4
```

means the global training job effectively has 16 independent 4-PE NVSHMEM
bootstrap worlds. From one rank's point of view, `NVSHMEM_TEAM_WORLD` means its
4-rank EP_MP group, not the 64-rank torch distributed world.

That is why the current EP use avoids the worst NVSHMEM problem:

```text
NVSHMEM world size == EP_MP group size
```

Symmetric allocations are collective over the EP_MP world, but that is exactly
the group that needs the EP buffers. There is no PP-vs-EP allocation mismatch
inside the current design.

## Why NVSHMEM Still Makes Sense For Current EP

NVSHMEM is still justified when all of the following are true:

- The addressability universe is exactly the EP_MP group.
- The operation is rowwise/fine-grained and does not look like a clean NCCL
  collective.
- We want one-sided put/get from custom kernels instead of a two-sided
  send/recv rendezvous.
- The code can fuse routing, copying, scaling, combining, and TBO-specific
  ordering in OLMo-owned CUDA kernels.
- Symmetric allocation is naturally equal across PEs in the EP_MP world.

This is close to the current rowwise no-sync implementation. The main benefit is
not "NVSHMEM is faster than NCCL" in the abstract. The benefit is that OLMo gets
direct control over the exact rowwise data movement and synchronization shape.

## Why NCCL Is Better For PP And Multi-Axis Communication

NCCL has the better process-group model:

- one process can hold many NCCL communicators
- communicators can overlap in membership
- communicator-local registration is possible
- the model mirrors torch distributed process groups

NVSHMEM has a different model:

```text
one bootstrap world per process
many teams inside that world
world-collective symmetric heap allocation
```

That is fine when the NVSHMEM world is exactly EP_MP. It becomes painful when a
rank needs both EP and PP one-sided communication, because the union of EP and PP
edges may force a much larger NVSHMEM world. Once the world is larger, all
`nvshmem_malloc()` calls are collective over that larger world, which creates
the layer-count / buffer-size mismatch problem.

Therefore PP P2P should not force us to redesign EP around a larger NVSHMEM
world. NCCL one-sided P2P is a better PP candidate because it preserves the
communicator model while giving put/signal semantics.

## NCCL Options For EP

There are three NCCL families worth separating.

### Standard Torch/NCCL Collectives Or Two-Sided P2P

This is the most mature NCCL path. It is attractive if EP can be expressed as:

```text
pack local rows -> all_to_all / send_recv -> unpack/combine rows
```

The plain PyTorch version of this idea would use regular torch distributed
collectives on the EP_MP process group, for example `dist.all_to_all_single()`
or `dist.all_to_all()` backed by NCCL:

```text
local routing/sort
  -> packed send buffer
  -> torch.distributed all_to_all_single on EP_MP group
  -> local unpack/combine
```

This should remain in the design space as a correctness and maintenance
baseline. It is not the current main choice because it likely needs extra
pack/unpack staging, is less fused with the rowwise kernels, and may not preserve
the TBO/order-control behavior that motivated the OLMo-owned NVSHMEM path.

Potential advantages:

- mature NCCL scheduling and transport
- no custom NVSHMEM bootstrap or symmetric heap
- natural coexistence with DDP, PP, EP_DP, and EP_MP communicators
- easier operational model in PyTorch environments

Potential disadvantages:

- extra pack/unpack buffers may erase the win
- two-sided waits can reintroduce resident NCCL kernels
- rowwise/TBO ordering may require more staging than current kernels
- harder to fuse with custom scaling/combine logic

This path is worth benchmarking, but it should be treated as a new backend, not
as an obvious replacement.

### NCCL One-Sided RMA For EP

NCCL 2.29 `ncclPutSignal` / `ncclWaitSignal` could express rowwise remote writes
into registered peer windows.

Potential advantages:

- one-sided put/signal semantics similar to what we wanted from NVSHMEM
- overlapping communicators are allowed
- no NVSHMEM bootstrap-world allocation problem

Potential disadvantages:

- requires NCCL >= 2.29
- target memory must be NCCL-registered
- `sigIdx` and `ctx` are currently fixed to 0, so readiness has to be modeled
  through ordered signal counts
- PyTorch does not expose this API directly
- it may be awkward for highly irregular rowwise traffic unless we still build
  substantial custom CUDA/C++ infrastructure

This is a serious future EP candidate, but the first use should probably be PP
P2P because the PP payloads are dense, edge-local, and easier to slot-plan.

### NCCL Device-Initiated Communication / GIN

NCCL 2.28's device API and GIN path can initiate communication from CUDA
kernels. This is conceptually closer to the current EP NVSHMEM kernel style.

Potential advantages:

- may work with NCCL 2.28.x stacks
- can be fused into custom kernels
- may eventually support rowwise EP without host-launched per-transfer calls

Potential disadvantages:

- much more implementation complexity
- source and destination memory registration constraints need proof
- debugging becomes custom CUDA + NCCL device API + schedule/lifetime ordering
- wait kernels can still consume GPU resources

This path is worth a proof-of-concept only if we want a long-term NCCL-native
replacement for NVSHMEM rowwise kernels.

## Decision For Now

Keep current EP rowwise no-sync on NVSHMEM.

Reasons:

- It is already implemented and passing targeted tests.
- Its bootstrap world is exactly EP_MP, so the zero-waste allocation issue is
  currently contained.
- The operation is custom rowwise movement, not an obvious NCCL collective.
- PP's NVSHMEM problem does not imply EP's NVSHMEM design is wrong.

Do not expand NVSHMEM to PP in the EP+PP zero-waste target.

Reasons:

- PP and EP groups overlap differently.
- A single larger NVSHMEM world would make `nvshmem_malloc()` collective over
  ranks with different buffer needs.
- Multiple overlapping NVSHMEM worlds per process should not be assumed.

Prototype NCCL for EP only behind a backend abstraction and only with a clear
benchmark target.

## What Would Make Us Switch EP To NCCL

Switching EP from NVSHMEM to NCCL would make sense if a prototype shows:

- equal or better step time across the real MoE shapes
- lower or equal memory use, including pack/unpack or registered-window buffers
- no worse TBO behavior
- no new global synchronization or stream-ordering hazards
- a simpler operational story than maintaining NVSHMEM bootstrap/symmetric
  allocation code

The most likely NCCL migration path would be:

```text
1. keep NVSHMEM EP as production baseline
2. create an EP transport/backend interface if one does not already exist
3. prototype regular torch/NCCL all_to_all_single or all_to_all for a small
   shape
4. prototype NCCL RMA or device API only if standard NCCL cannot express the
   desired rowwise behavior efficiently
5. compare correctness, memory, step time, and profiler residency against
   current NVSHMEM
```

## Practical Architecture

Use different substrates where they fit:

```text
DDP / EP_DP:
  NCCL collectives

PP P2P:
  NCCL two-sided baseline
  NCCL one-sided RMA preferred prototype
  NCCL device API / GIN fallback or research path

EP_MP rowwise no-sync:
  current NVSHMEM backend remains the production baseline
  regular torch/NCCL all_to_all is a useful baseline, but not the main choice
  NCCL alternatives are benchmark candidates, not assumed replacements
```

This keeps NVSHMEM scoped to the place where its constraints are tolerable and
its one-sided semantics are useful. It also keeps NCCL responsible for the
process-group-shaped parts of the training system.

## References

- NCCL one-sided P2P API:
  https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html
- NCCL device-initiated communication:
  https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html
- NVSHMEM bootstrap/team notes:
  `/workspace/dev_notes/expert_parallel/nvshmem/bootstrap_world_and_teams.md`
- PP P2P transport notes:
  `/workspace/dev_notes/pipeline_parallel/p2p/one_sided_pipeline_p2p_design.md`
