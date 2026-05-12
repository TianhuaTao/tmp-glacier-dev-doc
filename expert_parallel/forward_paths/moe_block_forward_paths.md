# MoE Block Forward Path Map

Date: 2026-05-12

## Purpose

This note maps the MoE Fused V2 block forward implementations in OLMo-core.
The names have grown organically, and the important distinction is not only
"EP or no EP". The runtime also branches on no-sync communication, rowwise
communication, TBO, FP8, training/eval mode, and whether the block has routed
experts at all.

The main code entry points are:

- `OLMo-core/src/olmo_core/nn/moe/v2/block.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/model.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/no_ep.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_sync_tbo.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`

Local OLMo docs do not currently have a single path map for these variants; this
file is intended to be that map.

## First Split: Normal Forward vs TBO Forward

There are two top-level execution modes.

Normal model forward:

```text
MoEFusedV2Transformer.forward()
  -> _forwrad_one_block()  # current method name in model.py
  -> MoEFusedV2TransformerBlock.forward()
```

In this mode the block chooses between no-EP, sync EP, no-sync 1D EP, and
no-sync rowwise EP.

TBO model forward:

```text
MoEFusedV2Transformer.forward()
  -> forward_tbo()
  -> block.combined_forward_ep_tbo()
```

TBO does not go through `MoEFusedV2TransformerBlock.forward()` for MoE blocks.
It chunks the batch into two lanes, runs all dense blocks first, then drives MoE
blocks with dedicated two-batch-overlap functions. `combined_forward_ep_tbo()`
then dispatches again to the sync TBO path or one of the no-sync TBO paths.

Unlike normal block forward, the TBO dispatcher does not apply the
`ep_no_sync and self.training` guard before choosing no-sync. If a TBO block has
`ep_no_sync=True`, it enters the no-sync TBO family. Treat TBO as a training
runtime unless that behavior is explicitly revisited.

This is the most common source of confusion: "rowwise + TBO" is not
`combined_forward_ep_no_sync_rowwise()` with a TBO flag. It is a separate staged
implementation in `ep_no_sync_tbo_rowwise.py`.

## Normal Block Forward Decision Tree

The non-TBO branch in `MoEFusedV2TransformerBlock.forward()` is:

```text
if no routed experts:
  combined_forward_shared_only()
else if EP is disabled:
  combined_forward_no_ep()
else if ep_no_sync and training:
  if ep_no_sync_use_rowwise_all_to_all:
    combined_forward_ep_no_sync_rowwise()
  else:
    combined_forward_ep_no_sync_1d()
else:
  combined_forward_ep_1d()
```

Two details matter:

- EP no-sync is only used while `self.training` is true. Eval falls back to
  synced 1D EP because no-sync can freeze when ranks see different token counts.
- `ep_no_sync_use_2d_all_to_all=True` is no longer a real path. The code raises
  and says the 2D all-to-all path was removed.

## Path Summary

| Path | Selected when | File | Communication shape | Notes |
| --- | --- | --- | --- | --- |
| Shared-only | Block has no routed experts | `block.py` | none for routed experts | Runs attention plus shared experts only. |
| No-EP | Routed experts exist, `ep_enabled=False` | `no_ep.py` | none across EP ranks | All routed experts are local to the rank's model shard. Router indices are global expert IDs, but execution is local. |
| Sync 1D EP | `ep_enabled=True` and no-sync is off, or eval mode | `ep_sync_1d.py` | token-count all-to-all, variable-size token all-to-all, reverse all-to-all | Correctness baseline and eval-safe path. Uses host-side split sizes when required by the all-to-all implementation. |
| No-sync 1D EP | `ep_no_sync=True`, training, `ep_no_sync_use_rowwise_all_to_all=False` | `ep_no_sync_1d.py` | symmetric-memory vdev dispatch/combine with fixed rank capacity | Legacy no-sync path. Kept partly because 1D no-sync TBO shares its machinery. |
| No-sync rowwise EP | `ep_no_sync=True`, training, `ep_no_sync_use_rowwise_all_to_all=True` | `ep_no_sync_rowwise.py` | rowwise NVSHMEM dispatch/combine | Current production no-sync direction. Supports bf16 payloads and the rowwise FP8 no-TBO subpath. |
| Sync 1D EP + TBO | `model.tbo=True`, `ep_enabled=True`, block `ep_no_sync=False` | `ep_sync_tbo.py` | same synced 1D EP primitives, but overlapped across two batch lanes | Requires EP and even batch size. Dense blocks must precede all MoE blocks. |
| No-sync 1D EP + TBO | `model.tbo=True`, block `ep_no_sync=True`, rowwise flag false | `ep_no_sync_tbo_1d.py` | staged vdev dispatch/combine | Uses staged A/D/E/C/tail functions and two no-sync slots. |
| No-sync rowwise EP + TBO | `model.tbo=True`, block `ep_no_sync=True`, rowwise flag true | `ep_no_sync_tbo_rowwise.py` | staged rowwise NVSHMEM dispatch/combine | Uses one EP-group comm stream for rowwise collectives and per-lane slots. Rowwise FP8 is not implemented for TBO. |

## No-EP Path

`combined_forward_no_ep()` is the local MoE path:

```text
attention/residual/norm
  -> routed router
  -> optional shared router and shared experts on dense stream
  -> local permute by routed expert
  -> local routed experts grouped-mm
  -> local unpermute with router weights
  -> merge routed/shared
  -> MLP residual/norm
```

There is no EP group communication. The path can still need host-side expert
split sizes depending on the grouped-mm backend.

Use this as the mental model for single-rank or no-EP correctness. It is not the
portable checkpoint layout; optimizer/checkpoint topology handling is separate.

## Sync 1D EP Path

`combined_forward_ep_1d()` is the standard synced EP path:

```text
attention/residual/norm
  -> routed router
  -> all_to_all token counts across EP
  -> local permute by destination global expert/rank
  -> variable-size all_to_all to expert-owner ranks
  -> reorder received rows by local expert
  -> local routed experts
  -> reverse variable-size all_to_all to source ranks
  -> local unpermute/weighted merge
  -> merge routed/shared
  -> MLP residual/norm
```

The token-count exchange gives each rank the variable send/receive split sizes.
The implementation then copies split sizes to CPU when needed and calls
`ops.all_to_all_async()` for the token payload. This is robust and conceptually
simple, but it has synchronization/host interaction that no-sync paths were
designed to avoid.

Eval uses this path even if `ep_no_sync=True`.

## No-Sync 1D EP Path

`combined_forward_ep_no_sync_1d()` is the older no-sync EP implementation:

```text
router counts
  -> compute fixed rank capacity
  -> sync allowed splits and tail-drop decisions
  -> fused local permute/drop into symmetric dispatch buffer
  -> _DispatchVDevAutograd
  -> optional reorder by local expert
  -> routed experts
  -> _CombineVDevAutograd
  -> restore dropped rows, unpermute, and weighted merge
```

This path still has to make all ranks agree on capacity and kept rows, but it
does not use host-side variable split lists for the token payload. Instead it
uses symmetric-memory vdev dispatch/combine buffers sized by rank capacity.

The code itself labels this as legacy: rowwise no-sync is the production
no-sync path, while the 1D no-sync implementation remains useful because the
1D TBO path shares the same staged machinery.

## No-Sync Rowwise EP Path

`combined_forward_ep_no_sync_rowwise()` is the current rowwise no-sync path:

```text
router counts
  -> compute fixed rank capacity
  -> sync allowed splits and tail-drop decisions
  -> build dst_ranks/dst_rows route maps
  -> rowwise dispatch into rank-major expert input
  -> routed experts
  -> rowwise weighted combine back to local token order
  -> merge routed/shared
  -> MLP residual/norm
```

Unlike the 1D path, it does not first pack a dense send buffer and then unpack
with a normal all-to-all shape. The custom rowwise kernels move each routed row
to its destination row. This is why NVSHMEM is still attractive for this path:
we want one-sided custom row movement and combine behavior, not just a standard
collective.

Important subfeatures:

- Symmetric buffer lifetime leases protect forward activations whose backing
  symmetric buffers must survive until backward under PP/no-sync rowwise.
- Optional `rowwise_fp8.enabled` switches dispatch/combine payloads to MXFP8
  q/scales for no-TBO rowwise EP.
- `rowwise_fp8.fused_autograd` can fuse dispatch, expert compute, and combine
  into a larger custom autograd node when the FP8 prerequisites are met.
- Rowwise FP8 is intentionally disabled for TBO today because two lanes need
  per-lane q/scale symmetric buffers and lifetime handling.

Related notes:

- `dev_notes/expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `dev_notes/fp8/rowwise_ep/ep_no_tbo_assessment.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
- `dev_notes/expert_parallel/backends/nccl_vs_nvshmem.md`

## TBO Requirements

`MoEFusedV2Transformer.forward_tbo()` enforces or assumes:

- EP must be enabled.
- Local batch size must be even so it can split into `x0` and `x1`.
- Dense blocks must come before MoE blocks; once a MoE block appears, later
  dense blocks are not allowed.
- With EP no-sync, `ep_no_sync_shared_slots >= 2`.
- The check runs during forward because PP may alter which layers live on a
  given model part.

TBO is primarily a schedule transformation for MoE blocks. It overlaps two
half-batches through each MoE block by letting one lane carry a pending context
while the other lane advances.

## Sync 1D EP + TBO

`ep_sync_tbo.py` implements TBO for the synced 1D EP path. It still uses the
same high-level communication primitives as `combined_forward_ep_1d()`:

```text
token-count all_to_all
  -> token all_to_all
  -> local experts
  -> reverse all_to_all
```

The difference is staging. For each MoE block, x0 is advanced while x1 either
starts fresh or finishes the previous block's pending reverse all-to-all and
local tail work. The pending state is a `SyncedTboPendingContext` carrying:

- `global_x`
- send/receive counts
- local unpermute metadata
- router weights
- shared expert output
- attention residual output
- the block that created the pending work

The final model step calls `_tbo_last_step()` to finish the last x1 pending
context and then runs the LM head for both halves.

## No-Sync 1D EP + TBO

`ep_no_sync_tbo_1d.py` decomposes the 1D no-sync path into stages:

```text
A: attention, router, shared expert launch, capacity/drop, local permute
D: dispatch launch on no-sync comm stream
E: wait dispatch, reorder by local expert, run routed experts
C: combine launch on no-sync comm stream
Tail: wait combine/shared, restore/drop/unpermute, merge, residual/norm
```

`combined_forward_ep_no_sync_tbo()` interleaves these stages across lane 0 and
lane 1. It returns the completed output for x0 and a pending context for x1.
The pending x1 context is completed either by the next MoE block or by the
model-level `_tbo_last_step()`.

This path requires torch grouped-mm support and no host-side split-size
communication. It raises if the rowwise flag is set, because rowwise TBO lives
in `ep_no_sync_tbo_rowwise.py`.

## No-Sync Rowwise EP + TBO

`ep_no_sync_tbo_rowwise.py` is the rowwise version of the staged TBO path:

```text
A: attention, router, capacity/drop, dst_ranks/dst_rows route maps
D: rowwise dispatch launch
E: wait dispatch, launch shared expert if needed, run routed experts
C: rowwise weighted combine launch
Tail: wait combine/shared, merge, residual/norm
```

Differences from no-sync 1D TBO:

- Dispatch/combine use rowwise NVSHMEM autograd functions.
- The comm stream is keyed by EP group name, not block id, so all rowwise
  collectives for one NVSHMEM team are observed in a single order.
- Buffers are selected per lane through `ep_no_sync_slot_for_lane()`.
- Optional symmetric combine buffers and lifetime leases follow the rowwise
  no-sync buffer rules.
- Rowwise FP8 fails closed here. The code raises until per-lane FP8 q/scale
  buffers are implemented.

Related note:

- `dev_notes/expert_parallel/nvshmem/tbo_comm_stream_ordering.md`

## FP8 Placement

FP8 is not a separate top-level MoE block forward implementation.

Current FP8 work is a subpath of no-sync rowwise EP:

```text
ep_no_sync_use_rowwise_all_to_all=True
rowwise_fp8.enabled=True
model.tbo=False
```

In that case rowwise dispatch/combine move MXFP8 q/scales instead of bf16 row
payloads, and routed experts consume prequantized inputs/weights where possible.
When TBO is enabled, rowwise FP8 raises because the two-lane path does not yet
have the needed per-lane q/scale symmetric-buffer contract.

So the practical matrix is:

| Mode | BF16 rowwise | Rowwise FP8 |
| --- | --- | --- |
| No TBO | implemented | implemented for controlled runs |
| TBO | implemented | fails closed |

## Naming Guidance

Use these names in notes and PRs:

- `no-EP`: local routed-expert execution, no EP communication.
- `sync 1D EP`: token-count sync plus variable-size all-to-all.
- `no-sync 1D EP`: legacy symmetric-memory vdev dispatch/combine.
- `no-sync rowwise EP`: rowwise NVSHMEM dispatch/combine.
- `sync 1D EP + TBO`: synced EP path under model-level two-batch overlap.
- `no-sync 1D EP + TBO`: staged 1D no-sync TBO path.
- `no-sync rowwise EP + TBO`: staged rowwise no-sync TBO path.
- `rowwise FP8`: FP8 payload/compute subpath of no-sync rowwise EP, not a
  separate top-level block dispatcher.

Avoid saying simply "EP-rowwise" without clarifying whether TBO and FP8 are
enabled. Those two flags change the implementation file and the buffer lifetime
rules.
