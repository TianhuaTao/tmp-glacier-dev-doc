# Rowwise TBO NVSHMEM Comm Stream Ordering

Date: 2026-05-04

## Summary

For MoE EP no-sync with rowwise all-to-all and two-batch overlap (TBO), all
rowwise NVSHMEM dispatch/combine collectives for a given EP group must be
enqueued on one group-scoped CUDA stream.

The functional fix is to use:

```python
get_or_init_stream(id=f"ep_no_sync_rowwise_comm_{group_name}", priority=0)
```

instead of a per-block stream such as:

```python
get_or_init_stream(id=f"ep_no_sync_rowwise_comm_block_{block_idx}", priority=0)
```

This keeps the dispatch and combine NVSHMEM collectives in a single device-side
order for the EP group.

## Why This Is Necessary

The rowwise CUDA path launches NVSHMEM stream barriers and collective kernels:

- `rowwise_dispatch_put(...)` uses `nvshmemx_barrier_on_stream(...)` before the
  collective launch and again after it.
- `rowwise_combine_get(...)` uses `nvshmemx_barrier_on_stream(...)` before its
  collective get launch, then performs a local reduction.

These barriers/collectives are issued against the same NVSHMEM team. For a given
team, peers must observe compatible collective ordering. If rank A enters
collective sequence `block1-dispatch, block2-dispatch, block1-combine` while rank
B's CUDA streams make it observe `block2-dispatch, block1-dispatch,
block1-combine`, the team can hang even though Python enqueued operations in a
reasonable-looking order on every rank.

The previous TBO rowwise implementation used one comm stream per block. That
allowed independent block streams to race at the device level. TBO increases the
chance of this because it intentionally overlaps lane 0 and lane 1 work, and it
keeps a previous block's lane pending while launching work for the current block.

A single EP-group comm stream serializes the NVSHMEM collective sequence without
turning off TBO compute overlap. Dense/attention/expert work can still overlap on
their existing streams; only the NVSHMEM rowwise collective launch order is
serialized.

## Lanes And Slots

TBO uses two logical lanes:

- `lane_id=0`
- `lane_id=1`

The training config uses
`ExpertParallelConfig(path="rowwise_nvshmem", schedule="tbo", shared_slots=2)`
when TBO is enabled. Slot selection is:

```python
slot_idx = (base_slot + lane_id) % num_slots
```

Therefore, within one block, lane 0 and lane 1 do not accidentally use the same
slot. Adjacent blocks can intentionally reuse slots because the model has a
bounded shared symmetric-memory pool. That reuse is safe only if all rowwise
NVSHMEM collectives that access those buffers are observed in the same order
across the EP group.

So the dry-run hang was not caused by lane 0/lane 1 choosing the same slot. It
was caused by collective ordering becoming ambiguous across per-block comm
streams.

## EP16 Prewarm Sizing

For cross-node EP with TBO, symmetric-buffer prewarm must size allocations for a
single TBO lane, not for the full local microbatch before TBO splits it.

The model forwards TBO input as two halves. In other words, if the local
microbatch has `N` tokens, each TBO lane processes `N / 2` tokens. Rowwise
dispatch, combine, and combine-gather capacities should therefore be computed
from `N / 2` during symmetric-memory prewarm.

The incorrect behavior was:

```text
prewarm capacity = full local microbatch size
runtime TBO lane capacity = full local microbatch size / 2
```

That created oversized symmetric tensors during prewarm. Worse, when the runtime
asked for the real smaller TBO-lane shape, the exact-shape cache lookup treated
it as a miss and attempted a new symmetric allocation/rendezvous inside the dry
run. For EP16 this can hang because the runtime path is no longer a deliberately
planned collective prewarm point.

The fix is:

- When `self.tbo` is enabled, divide `max_local_microbatch_size` by two before
  computing `num_out_tokens`, `rank_capacity`, `combine_out_cap`, and
  `combine_gather_cap`.
- Prewarm every TBO shared slot, not only the block's current default slot.
- Keep the symmetric-cache lookup able to serve smaller leading-dimension
  requests from a larger cached tensor as a fallback for genuinely smaller later
  batches, but the normal TBO dry-run path should now hit exact-size buffers.

Validation on EP16 + TBO showed the dry run completing and entering epoch 1. The
rank-0 symmetric allocation report also dropped from `9.492 GiB` to `4.746 GiB`,
which matches the expected two-lane split.

## What Was Tested

Training command:

```bash
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 8 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260429-l001.py \
  train OLMoE3-dev-260429-l001 localhost
```

Observed behavior:

| Variant | Result |
| --- | --- |
| Original per-block rowwise comm streams | Hung in forward/backward dry run |
| Add CUDA post-barrier after `rowwise_combine_get` only | Still hung |
| Use one EP-group rowwise comm stream, no CUDA source change | Dry run completed; epoch 1 started |

Representative passing log:

```text
/tmp/olmo_tbo_single_comm_stream_no_post_barrier.log
```

Important lines:

```text
Starting forward/backward dry-run batch...
Dry-run complete
Starting epoch 1...
```

The run was then stopped manually so it would not continue training.

## Design Rule

For rowwise EP no-sync:

```text
One NVSHMEM team => one comm stream for rowwise collectives that use that team.
```

Do not key the rowwise comm stream by block when TBO is enabled. If future work
adds more lanes, more shared slots, or new rowwise collective kernels, keep this
rule unless the CUDA/NVSHMEM layer is changed to provide an explicit ordering
mechanism across streams.

This rule applies to dispatch and combine because both call into the same
rowwise symmetric-memory extension and operate on the same EP group's NVSHMEM
team.

## Code Pointers

- TBO rowwise dispatch launch stream:
  `/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`
- TBO rowwise combine launch stream:
  `/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`
- Lane-to-slot mapping:
  `/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_buffers.py`
- Rowwise CUDA NVSHMEM barriers and collective launches:
  `/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu`
