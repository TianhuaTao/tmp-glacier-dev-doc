# MoE Block Forward Path Map

Date: 2026-06-23

## Purpose

This note maps the MoE Fused V2 block forward implementations in OLMo-core.
The names have grown organically, and the important distinction is not only
"EP or no EP". The runtime also branches on no-sync communication, rowwise
communication, TBO, FP8, training/eval mode, and whether the block has routed
experts at all.

The main code entry points are:

- `OLMo-core/src/olmo_core/nn/ddp/block.py`
- `OLMo-core/src/olmo_core/nn/ddp/model.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_config.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/no_ep.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tma_ibgda.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_wave.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`

`OLMo-core/src/olmo_core/nn/moe/v2/block.py` is now a compatibility import for
`OLMoDDPTransformerBlock`; current behavior lives in the DDP block/model files.

## First Split: Normal Forward vs TBO Forward

There are two top-level execution modes.

Normal model forward:

```text
OLMoDDPTransformer.forward()
  -> _forwrad_one_block()  # current method name in model.py
  -> OLMoDDPTransformerBlock.forward()
```

In this mode the block chooses between no-EP, sync EP, no-sync 1D EP, and
no-sync rowwise EP.

TBO model forward:

```text
OLMoDDPTransformer.forward()
  -> forward_tbo()
  -> block.combined_forward_rowwise_nvshmem_tbo()
```

TBO does not go through `OLMoDDPTransformerBlock.forward()` for MoE blocks. It
chunks the batch into two lanes, runs all dense blocks first, then drives MoE
blocks with the dedicated rowwise-NVSHMEM two-batch-overlap function.

Unlike normal block forward, the TBO dispatcher is not a general EP-path
dispatcher anymore. `ExpertParallelConfig` validates that TBO is only used with
`path="rowwise_nvshmem"`.

This is the most common source of confusion: "rowwise + TBO" is not
`combined_forward_ep_no_sync_rowwise()` with a TBO flag. It is a separate staged
implementation in `ep_no_sync_tbo_rowwise.py`.

## Normal Block Forward Decision Tree

The non-TBO branch in `OLMoDDPTransformerBlock.forward()` is:

```text
if no routed experts:
  combined_forward_shared_only()
else if EP is disabled:
  combined_forward_no_ep()
else if block.ep.no_sync and training:
  if block.ep.path == wave_mega:
    combined_forward_ep_wave()
  else if block.ep.path == rowwise_tma_ibgda:
    combined_forward_ep_no_sync_tma_ibgda()
  else if block.ep.path == rowwise_nvshmem:
    combined_forward_ep_no_sync_rowwise()
  else if block.ep.path == no_sync_1d:
    combined_forward_ep_no_sync_1d()
else:
  combined_forward_ep_1d()
```

Two details matter:

- EP no-sync is only used while `self.training` is true. Eval falls back to
  synced 1D EP because no-sync can freeze when ranks see different token counts.
- `no_sync_2d_removed` is not a real path. The config raises and says the 2D
  all-to-all path was removed.
- `rowwise_tma_ibgda` and `wave_mega` are experimental opt-in paths. They are
  intentionally not defaults.

## Path Summary

| Path | Selected when | File | Communication shape | Notes |
| --- | --- | --- | --- | --- |
| Shared-only | Block has no routed experts | `block.py` | none for routed experts | Runs attention plus shared experts only. |
| No-EP | Routed experts exist, `ep_enabled=False` | `no_ep.py` | none across EP ranks | All routed experts are local to the rank's model shard. Router indices are global expert IDs, but execution is local. |
| Sync 1D EP | `ep_enabled=True` and `block.ep.path == "sync_1d"`, or eval mode | `ep_sync_1d.py` | token-count all-to-all, variable-size token all-to-all, reverse all-to-all | Correctness baseline and eval-safe path. Uses host-side split sizes when required by the all-to-all implementation. |
| No-sync 1D EP | `block.ep.path == "no_sync_1d"`, training | `ep_no_sync_1d.py` | symmetric-memory vdev dispatch/combine with fixed rank capacity | Legacy no-sync path. TBO is removed for this path. |
| Rowwise NVSHMEM EP | `block.ep.path == "rowwise_nvshmem"`, training | `ep_no_sync_rowwise.py` | rowwise NVSHMEM dispatch/combine | Current production no-sync direction. Supports bf16 payloads and the rowwise FP8 no-TBO subpath. |
| Rowwise TMA/IBGDA EP | `block.ep.path == "rowwise_tma_ibgda"`, training | `ep_no_sync_tma_ibgda.py` | experimental TMA/IBGDA rowwise dispatch/combine | BF16-only experimental transport replacement. Not the default; TBO and FP8 reject. |
| Wave/Mega EP | `block.ep.path == "wave_mega"`, training flag set but run under `torch.no_grad()` | `ep_wave.py` | experimental BF16 MegaMoE peer-group forward | Forward-only/no-grad bring-up path. Not a training backend until backward exists. |
| Rowwise NVSHMEM EP + TBO | `model.tbo=True`, `block.ep.path == "rowwise_nvshmem"`, `block.ep.schedule == "tbo"` | `ep_no_sync_tbo_rowwise.py` | staged rowwise NVSHMEM dispatch/combine | Uses one EP-group comm stream for rowwise collectives and per-lane slots. Rowwise FP8 is not implemented for TBO. |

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

Eval uses this path even if `block.ep.no_sync` is true.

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

`OLMoDDPTransformer.forward_tbo()` enforces or assumes:

- EP must be enabled.
- Every routed MoE block must have
  `ExpertParallelConfig(path="rowwise_nvshmem", schedule="tbo")`.
- Local batch size must be even so it can split into `x0` and `x1`.
- Dense blocks must come before MoE blocks; once a MoE block appears, later
  dense blocks are not allowed.
- With TBO, `block.ep.shared_slots >= 2`.
- The check runs during forward because PP may alter which layers live on a
  given model part.

TBO is primarily a schedule transformation for MoE blocks. It overlaps two
half-batches through each MoE block by letting one lane carry a pending context
while the other lane advances.

## Removed TBO Paths

`ep_sync_tbo.py` and `ep_no_sync_tbo_1d.py` are kept only as guards/historical
implementation context. They raise and redirect callers to
`ExpertParallelConfig(path="rowwise_nvshmem", schedule="tbo")`. Current TBO is
rowwise NVSHMEM only.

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
block.ep.path == rowwise_nvshmem
rowwise_fp8.enabled=True
block.ep.schedule == normal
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
- `rowwise NVSHMEM EP`: production rowwise NVSHMEM dispatch/combine.
- `rowwise TMA/IBGDA EP`: experimental BF16 rowwise transport replacement.
- `wave/Mega EP`: experimental BF16 forward-only/no-grad MegaMoE path.
- `rowwise NVSHMEM EP + TBO`: staged rowwise no-sync TBO path.
- `rowwise FP8`: FP8 payload/compute subpath of no-sync rowwise EP, not a
  separate top-level block dispatcher.

Avoid saying simply "EP-rowwise" without clarifying whether TBO and FP8 are
enabled. Those two flags change the implementation file and the buffer lifetime
rules.
