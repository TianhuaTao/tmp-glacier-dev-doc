# Rowwise Symmetric Buffer Lifetime Leases

Date: 2026-05-12

## Scope

This note documents the symmetric-buffer lease design used by the EP no-sync
rowwise path. The design is primarily about lifetime correctness under pipeline
parallelism, but it also covers FP8 q/scale payloads, optional symmetric combine
outputs, dry-run prewarm, and activation checkpointing.

Main code paths:

- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_buffers.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/model.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`

The historical bug note is:

- `dev_notes/pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md`

## Why Leases Exist

The EP no-sync rowwise path uses symmetric memory as the source/destination for
NVSHMEM-style rowwise dispatch and combine. Some of these buffers are only
transient scratch, but some become autograd-visible payloads.

The critical example is `dispatch_out`:

```text
rowwise dispatch forward writes dispatch_out
  -> routed up/gate grouped-mm uses dispatch_out as activation input
  -> grouped-mm saves that input by reference for Wgrad
  -> backward later reads the saved input
```

Without lifetime ownership, a later forward can reuse the same symmetric
`dispatch_out` storage before the earlier grouped-mm backward computes Wgrad.
This is easy to hit with PP because a rank may run several forwards before the
matching backwards execute.

The bug is not FP8-only. BF16 can silently compute wrong Wgrad from stale but
finite activation-like values. FP8 tends to fail louder because stale q/scales
can dequantize to huge values and produce `inf` grad norms.

Autograd version counters do not protect us here because the writes happen
through custom symmetric-memory kernels and detached aliases.

## Design Rule

Separate two classes of symmetric buffers:

```text
transient scratch
    can be reused by schedule/TBO slots once the rowwise op finishes

lifetime payloads
    may be saved by autograd or consumed by a later backward, so reuse must be
    controlled by the autograd lifetime
```

The lease system owns only lifetime payloads. It does not replace all symmetric
buffer caching.

## What Is Leased When Leases Are Active

When the runtime chooses the lease path, current lifetime leases cover:

- BF16 `dispatch_out`
- FP8 `dispatch_out_q`
- FP8 `dispatch_out_scales`
- optional BF16 `combine_out`
- optional BF16 `combine_gather`
- optional FP8 `combine_gather_q`
- optional FP8 `combine_gather_scales`

`dispatch_in`, split metadata, offsets, `combine_in`, and other scratch tensors
remain ordinary cached/shared symmetric buffers unless a future bug proves they
need autograd lifetime ownership.

Whether the runtime chooses the lease path is configuration-dependent. The
payload list above says what must be protected when a forward can save the
payload for a later backward; it does not mean every run allocates these leases.

## Setup-Dependent Lifetime Policy

The rowwise no-sync path has three storage policies:

```text
lifetime lease
    payload can be saved by autograd and reused only after backward releases it

shared scratch pool
    symmetric tensors reused across blocks/stages when the forward does not
    need to preserve them for backward

per-block static cache
    resident fallback when a tensor is scratch but cannot be shared safely
```

The important modes are:

| Setup | Lifetime behavior | Resident-memory consequence |
| --- | --- | --- |
| Training, no recompute/checkpoint | Use leases for autograd-visible rowwise payloads. | PP 1F1B outstanding forward count controls how many slots each block prewarms. |
| `PER_LAYER_RECOMPUTE=True` / `recompute_each_block=True` | Force rowwise payloads into scratch mode. The original checkpointed forward does not hold leases; backward recomputes the payloads that real backward consumes. | Avoids multiplying large FP8 dispatch q/scales by PP high-water. With shared slots enabled, local PP stages can use one shared scratch set per rank. |
| `recompute_all_blocks_by_chunk=True` | Same scratch policy as per-layer recompute for blocks in the chunk. | No lifetime lease high-water for those checkpointed block payloads. |
| `recompute_block_keys` partial checkpointing | Checkpointed blocks use scratch; non-checkpointed blocks still use leases. | Mixed resident footprint. Do not assume the whole rank can share one global scratch set unless all local PP parts are checkpointed. |
| `torch.no_grad()` / eval | No leases. | Scratch/static buffers only. |
| TBO | Uses shared slots/lanes for transient buffers; non-checkpointed autograd-visible payloads still need leases. | Slot count is driven by TBO lanes plus any active lifetime leases. |
| `torch.compile` with checkpointing | The model marks checkpointed blocks up front and forces scratch mode instead of relying on Python checkpoint-context detection inside the compiled path. | Compile should not reintroduce the old conservative lease high-water for recomputed blocks. |

The rule of thumb is:

```text
If the setup saves a symmetric payload for a later backward, lease it.
If the setup recomputes that payload before the real backward uses it, share it
as scratch instead.
```

Changing recompute, PP schedule, TBO, or shared-slot knobs changes which side of
that line a buffer is on. Re-evaluate both correctness lifetime and resident
memory when changing those knobs.

## Lease Objects

The core data structures are in `ep_no_sync_buffers.py`:

```text
_NoSyncSymmLeaseTensorSpec
    name, shape, dtype, device

_NoSyncSymmLease
    points to one slot in one pool
    exposes tensor(name)
    releases the slot exactly once

_NoSyncSymmLeasePool
    owns slots for one block and one logical payload type
    tracks free and in-use slots
    records high_water
    freezes after dry run
```

Pools are per block and per payload family. For example:

```text
block17:dispatch_out
block17:dispatch_out_rowwise_fp8
block17:combine_out
block17:combine_gather
```

This is intentional. Each MoE block has its own rowwise payload lifetimes, so a
global lease pool would mix unrelated block pressure and complicate sizing.

## Acquire And Release Flow

The forward path acquires a lease before launching the rowwise op, then passes
the non-tensor lease object into the custom autograd function. The lease is
stored on `ctx`, and backward releases it after the payload is no longer needed.

BF16 dispatch:

```text
acquire_ep_no_sync_dispatch_out_lease()
  -> _DispatchRowwiseAutograd.apply(..., dispatch_out_lease, ...)
  -> _DispatchRowwiseAutograd.backward()
  -> ctx.dispatch_out_lease.release()
```

FP8 dispatch:

```text
acquire_ep_no_sync_fp8_dispatch_out_lease()
  -> lease owns dispatch_out_q and dispatch_out_scales
  -> _DispatchRowwiseFP8Autograd.apply(..., dispatch_out_lease, ...)
  -> _DispatchRowwiseFP8Autograd.backward()
  -> ctx.dispatch_out_lease.release()
```

BF16 combine:

```text
acquire_ep_no_sync_combine_out_lease()
acquire_ep_no_sync_combine_gather_lease()
  -> _RowwiseCombineWeightedAutograd.apply(..., leases, ...)
  -> _RowwiseCombineWeightedAutograd.backward()
  -> ctx.symm_combine_out_lease.release()
  -> ctx.symm_gathered_routes_lease.release()
```

The release point is deliberately in backward, not in the scheduler. Autograd is
the component that knows when the saved payload has actually been consumed.

## BF16 Dispatch Lifetime

The BF16 dispatch lifetime is:

```text
forward acquire lease
  -> rowwise_dispatch_put writes leased dispatch_out
  -> routed up/gate grouped-mm saves dispatch_out as Wgrad LHS
  -> grouped-mm backward reads dispatch_out for Wgrad
  -> grouped-mm dgrad may write into dispatch_out
  -> dispatch backward consumes dispatch_out to produce source grad
  -> dispatch backward releases lease
```

The key safety property is that the slot cannot be returned to the free list
until the final dispatch backward runs.

## FP8 Dispatch Lifetime

The FP8 path has the same lifetime shape, but the true payload is q/scales:

```text
dispatch_out_q
dispatch_out_scales
```

The logical high-precision tensor returned by the FP8 dispatch autograd function
is not the authoritative storage. Routed experts consume the q/scales side
payload, and Wgrad reconstructs its LHS from those saved q/scales.

Therefore the lease owns both q and scales together. Reusing only one of them
early would be equally incorrect.

## Lease vs Shared Slots

There is also `_NoSyncSymmSharedPool`, used for bounded shared symmetric slots,
especially TBO lanes. That pool is a storage reuse mechanism, not an autograd
lifetime mechanism.

When a payload is leased, `get_ep_no_sync_buffers()` excludes that payload from
the shared transient slot:

```text
include_dispatch_out = need_dispatch_out and share_dispatch_out and not lease_dispatch_out
include_combine_out  = need_combine_out  and share_combine_out  and not lease_combine_out
```

This prevents one tensor from being managed by both the TBO/shared-slot policy
and the autograd lease policy.

With recompute enabled, rowwise FP8 `dispatch_out_q/scales` can use
`_NoSyncSymmSharedPool` when `share_dispatch_out=True`, because the
original checkpointed forward does not preserve those q/scales for a later
Wgrad. `combine_in_q/scales` are also scratch and can use the same shared pool.

Under PP, each local `MoEFusedV2Transformer` model part used to construct its
own shared pool. For fully recomputed local PP parts, the train module now
passes the same `_NoSyncSymmSharedPool` through `apply_ep()` so local stages on
one rank reuse one scratch set, provided they have the same EP process group and
`shared_slots` value.

## FP8 Combine-Gather Cache-Miss Lease Leak

Date: 2026-07-03

Observed symptom:

```text
two-node rowwise_nvshmem EP
USE_FP8=False works
USE_FP8=True reaches dry-run microbatch 2 slowly or appears hung
```

This happened while running:

```text
src/scripts/train/OLMoE3-dev-260614-u002.py
```

The immediate NVSHMEM requirement was already known: inter-node IBGDA PUT/GET
needs the relevant local endpoint to be symmetric. For rowwise FP8 this means
the forward/backward dispatch and combine staging q/scale tensors must use
symmetric storage when the operation crosses nodes.

After adding symmetric FP8 `dispatch_in` and `combine_gather` staging, the
remaining bug was not another missing endpoint. It was ownership loss in the
lease path.

The rowwise FP8 forward first asks for a cached/static FP8 buffer wrapper:

```python
fp8_buffers = get_cached_ep_no_sync_rowwise_fp8_buffers(...)

if fp8_buffers is None:
    fp8_buffers = get_ep_no_sync_rowwise_fp8_buffers(...)
```

That `if fp8_buffers is None` branch is the cache-miss path. The bug was that
the cache-miss/static setup could acquire a `combine_gather` lifetime lease, and
then the runtime lifetime path immediately acquired another `combine_gather`
lease and replaced the handle in `fp8_buffers`.

The bad lifetime sequence was:

```text
cache-miss/static setup:
    acquire combine_gather_rowwise_fp8 slot 0

runtime autograd lifetime path:
    acquire combine_gather_rowwise_fp8 slot 1
    replace fp8_buffers.combine_gather_lease with slot 1

backward:
    release slot 1

slot 0 is leaked because its handle was overwritten
```

With lease debug enabled, the signature was `combine_gather_rowwise_fp8`
`in_use` and `high_water` growing across dry-run microbatches even though the
runtime lease for each microbatch appeared to release correctly. This forced
fresh symmetric allocations/rendezvous in the forward path and made the later
dry-run microbatches look like a communication hang.

The fix is to keep static/cache-miss buffer setup out of lifetime ownership:

```python
lease_combine_gather=False
need_combine_gather=not fp8_lease_combine_gather
```

Then the runtime path acquires exactly one `combine_gather_rowwise_fp8` lease,
saves it through autograd, and releases it in backward. The passing debug
signature is slot 0 repeatedly acquired and released back to `in_use=0`, with
`high_water=1` for ordinary non-PP dry run.

This incident is a design warning: a buffer getter that sometimes returns
static scratch and sometimes acquires owned lifetime leases can silently drop
ownership when the returned wrapper is later replaced. Future refactoring should
make the lifetime classes explicit, for example:

```text
rowwise_pool.get_static_fp8_buffers(...)
rowwise_pool.acquire_fp8_lifetime_buffers(...)
```

Instead of one flag-heavy getter that can mix scratch and owned leases. A more
typed symmetric buffer pool or allocation API should make these states explicit:

- static scratch: reusable within the current rowwise phase
- autograd lifetime lease: acquired in forward, stored on ctx, released in
  backward
- PP/1F1B scheduled lease high-water: prewarmed from schedule shape but still
  owned/released by autograd
- shared-pool slot: storage reuse with aliasing rules, not a lifetime owner

The goal is not a large allocator rewrite for its own sake. The goal is to make
illegal ownership states hard to express: static setup should not be able to
acquire an autograd lifetime lease, and replacing a tensor wrapper should not
be able to orphan the handle that releases symmetric memory.

## Sizing vs Lifetime

There are two separate problems:

```text
sizing
    how many lease slots must exist before the PP schedule starts?

lifetime
    which specific slot is still owned by a forward whose backward has not
    consumed it?
```

The PP schedule-derived high-water only solves sizing. The lease solves
lifetime.

This distinction matters because symmetric-memory allocation is a collective
rendezvous. Dynamically allocating a new symmetric tensor inside PP dry run can
hang: different ranks are intentionally at different places in the pipeline
schedule. So slots should be prewarmed before the schedule begins.

But a prewarmed pool of `N` slots is not enough by itself. Without a lease, the
allocator still does not know which slot is safe to reuse. Autograd-owned leases
answer that question.

## PP High-Water Prewarm

When PP is enabled, the train module estimates the per-stage slot high-water
after constructing the local `PipelineSchedule`:

```text
walk schedule_impl.pipeline_order[rank]
  FORWARD       -> active[stage] += 1
  FULL_BACKWARD -> active[stage] -= 1
  high_water[stage] = max(high_water[stage], active[stage])
```

Each local model part receives the high-water for its pipeline stage. For
non-recomputed blocks, the count is per stage, not summed across local stages,
because each MoE block owns its own lease pools.

For recomputed blocks, the PP high-water is not the right resident-memory
multiplier for rowwise dispatch payloads. Those blocks force scratch mode, so
the relevant sizing knob is the shared scratch slot count instead of the
lifetime lease slot count.

If the schedule cannot be inspected, the fallback is the number of pipeline
microbatches.

Manual override:

```text
OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS
```

Older name still accepted:

```text
OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS
```

If either env var is set, that value is used by the lease prewarm path instead
of the schedule-derived PP count.

Non-PP uses the lean default of one lifetime slot for ordinary
non-checkpointed rowwise training.

## Dry-Run Freeze

`_NoSyncSymmLeasePool` freezes itself after the training global
`dry_run_done` flag is set.

Before freeze, a pool may grow if prewarm undersized it. After freeze, the pool
must not allocate or reshape. If all slots are in use, or a free slot does not
cover the requested shape/dtype/device, acquire raises.

This is a useful failure mode: after dry run, unexpected lease growth means the
prewarm policy was wrong or the runtime changed shape beyond what was planned.

Debug env:

```text
OLMO_MOE_SYMM_LEASE_DEBUG=1
OLMO_MOE_SYMM_LEASE_DEBUG_RANKS=0,1
```

The debug output includes allocation begin/end, prewarm slot count, free/in-use
count, high-water, bytes per slot, total resident bytes for that pool, and
acquire/release events. Use it when changing PP, recompute, capacity factor, or
FP8 block size so the resident lease footprint stays explainable.

## Activation Checkpointing

The rowwise path uses:

```python
lease_lifetime_buffers = (
    torch.is_grad_enabled()
    and not activation_checkpointing
    and not force_scratch_lifetime_buffers
)
```

So no leases are acquired for no-grad/eval forwards, forwards marked as
activation checkpointing, or blocks that the model has explicitly forced into
scratch mode because they are recomputed.

The reason is that non-reentrant checkpointed forwards discard saved tensors.
The backward recompute creates the payloads needed by the real backward path.
Holding leases during the original checkpointed forward would waste slots and
can make lifetime accounting look worse than it is.

For checkpointed forwards, `dispatch_out` may still need symmetric storage as a
rowwise PUT destination, but optional `combine_out` and `combine_gather`
symmetric staging are disabled so they fall back to temporary tensors.

This is deliberately decided from model setup as well as runtime context. The
compiled checkpoint path may use a no-op context function, so relying only on
Python-side checkpoint context detection can misclassify the original
checkpointed forward as ordinary training. `MoEFusedV2Transformer` sets
`block._ep_no_sync_force_scratch_lifetime_buffers` for checkpointed blocks
during prewarm/setup, and the rowwise forward honors that flag.

## Compile Friendliness

Lease acquire, prewarm, and free-list management stay in Python and are wrapped
with `torch.compiler.disable`. Compiled regions see normal tensor arguments.

The lease object is a non-tensor custom-autograd argument stored on `ctx`, just
like other runtime metadata such as process groups or group names. This keeps
the compiled graph from having to model the pool or slot allocator.

## What This Design Avoids

This design avoids:

- cloning BF16 dispatch outputs for Wgrad safety
- cloning FP8 q/scales before Wgrad
- coupling EP rowwise internals to PP stage IDs or microbatch IDs
- writing a schedule-indexed slot allocator for every PP/TBO/checkpointing
  variant
- dynamic symmetric-memory allocation after dry run

It does not remove the need to size memory carefully. It only gives each
prewarmed slot a correct lifetime owner.

## Rules Of Thumb

- If a symmetric tensor can be saved by autograd or used by a later backward,
  it probably needs a lease.
- If a symmetric tensor is only an immediate scratch source/destination inside a
  single rowwise op, cached/shared scratch is usually enough.
- Do not use PP schedule order as the lifetime oracle. Use PP schedule order
  only to prewarm enough slots.
- Do not lease a tensor and also include it in the shared transient slot.
- After dry run, new lease allocation should be treated as a bug.
