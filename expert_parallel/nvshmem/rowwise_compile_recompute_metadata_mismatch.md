# Rowwise NVSHMEM Compile + Recompute Metadata Mismatch

Date: 2026-06-26

## Status

Fix note / validation record.

## Summary

The rowwise NVSHMEM path hit activation-checkpoint metadata mismatch when
combined with `torch.compile` and per-block non-reentrant recompute:

```bash
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 8 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260623-testrun14-nopp-ep4-bf16-recompute.py \
  train OLMoE3-dev-260623-testrun14-nopp-ep4-bf16-recompute localhost
```

There were two related problems:

1. `build_rowwise_route_maps()` used `torch.argsort(..., stable=True)`.
   AOTAutograd lowered this through tuple-returning `aten.sort`, then failed
   min-cut partitioning under compile + recompute + rowwise stream/control
   dependencies.
2. After replacing `argsort`, checkpoint metadata still mismatched because
   recompute saved three extra scalar tensors from detached rowwise metric
   accumulation. That shifted the saved-tensor stream even though the actual
   model tensor shapes later aligned again.

`TorchDispatchMode` is not the production solution. It is useful only as a
diagnostic microscope for finding the saved-tensor mismatch.

## Symptom

The original AOTAutograd failure around route-map construction looked like:

```text
conflict node: sort
sort cannot recompute: not in recomputable allowlist
sort cannot save: non-tensor output
```

After removing `argsort`, the failure changed to a checkpoint metadata mismatch.
The diagnostic hook showed:

```text
forward_count=323
recompute_count=323
first_mismatch=50
best_alignment shift=3:matches=280
```

At the mismatch:

```text
forward idx 50:   shape=(1024, 4) dtype=int64
recompute idx 50: scalar float32
recompute idx 51: scalar float32
recompute idx 52: scalar float32
recompute idx 53: aligned with forward idx 50
```

This means the problem was saved-tensor ordering, not a different output shape.
Recompute inserted three extra scalar saves before returning to the same tensor
sequence.

## Root Cause

The three extra scalar saves came from rowwise metric accumulation:

```text
drop-token sum add
total-token sum add
symm-util max
```

In the original checkpointed forward, those metric fields were initially
`None`, so the code mostly assigned tensors to Python object state.

During recompute, the fields already existed from the original forward, so the
same code performed tensor arithmetic:

```text
existing_metric + new_metric
torch.maximum(existing_util, new_util)
```

Those tensor ops were seen by AOTAutograd/checkpointing and introduced extra
saved tensors during recompute only. Non-reentrant checkpoint requires the
original forward and recompute to save tensors with matching metadata and order,
so the extra scalar ops shifted the stream and produced the metadata mismatch.

The rowwise metrics are detached logging/monitoring state. They are not the
router auxiliary loss. Aux loss attachment still needs to remain in the graph.

## Production Fix

### 1. Remove `argsort` From Route-Map Construction

`build_rowwise_route_maps()` now computes stable per-expert in-bucket positions
without sorting:

```text
for each expert:
  expert_mask = bucket_ids == expert
  expert_pos = cumsum(expert_mask) - 1
  pos_in_bucket = where(expert_mask, expert_pos, pos_in_bucket)
```

This avoids tuple-returning `aten.sort` in the compiled rowwise route-map graph.

Relevant file:

```text
OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py
```

### 2. Suppress Detached Rowwise Metrics For Compiled Checkpointed Rowwise Blocks

For compiled + checkpointed rowwise blocks, setup assigns a static rowwise
checkpoint state for the storage policy only:

```text
activation_checkpointing=True
accumulate_routed_aux_loss_metrics=None
```

The rowwise forward path now guards detached rowwise transport metric
accumulation on `not activation_checkpointing`. This keeps the three scalar
transport-metric ops out of both the original checkpointed forward and
recompute.

Router metrics are different. They must continue to accumulate in the original
forward, otherwise `batch_size_per_expert` stays zero and:

```text
load imbalance = max(batch_size_per_expert) / mean(batch_size_per_expert)
               = 0 / 0
               = nan
```

The `None` router metric flag lets `_attach_routed_aux_loss()` use the existing
recompute detector:

```text
original checkpointed forward: accumulate router metrics
recompute during backward:     do not accumulate router metrics
```

This keeps the original checkpointed forward and recompute on the same
tensor-producing path without installing a `TorchDispatchMode` in production.
Aux loss is still attached to the model output; only detached rowwise transport
metrics are skipped for activation-checkpointed rowwise blocks.

Relevant files:

```text
OLMo-core/src/olmo_core/nn/ddp/model.py
OLMo-core/src/olmo_core/nn/ddp/block.py
OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py
OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_wave.py
OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tma_ibgda.py
OLMo-core/src/olmo_core/nn/moe/v2/ep_wave.py
```

### 3. Avoid Another Tuple-Returning Op In Shared Experts

Shared expert SwiGLU split changed from:

```python
up, gate = up_gate.unbind(dim=2)
```

to:

```python
up = up_gate.select(2, 0)
gate = up_gate.select(2, 1)
```

Relevant file:

```text
OLMo-core/src/olmo_core/nn/moe/v2/shared_experts.py
```

### 4. Keep Compile Enabled, Work Around Inductor Memory Planning

After fixing the checkpoint metadata mismatch, Inductor backward compile hit:

```text
torch._inductor.memory.compute_memory_timeline
assert end_step_snode is not None
```

For `compile_model=True` with recompute enabled, setup disables only these
Inductor memory-planning heuristics:

```text
torch._inductor.config.reorder_for_peak_memory = False
torch._inductor.config.allow_buffer_reuse = False
```

This is not disabling `torch.compile`. The model still logs:

```text
Applied torch.compile() to the model
```

The earlier private Dynamo LRU-cache workaround
`torch._C._dynamo.eval_frame._set_lru_cache(False)` was tested and removed; it
is not required for the fixed path.

Relevant file:

```text
OLMo-core/src/olmo_core/train/train_module/transformer/ddp_train_module.py
```

## Diagnostic Hooks

An env-gated checkpoint metadata debug hook remains available:

```bash
export OLMO_CHECKPOINT_METADATA_DEBUG=1
export OLMO_CHECKPOINT_METADATA_DEBUG_RANKS=0
```

It reports forward/recompute metadata counts, first mismatch, local window, and
best shift alignment when PyTorch raises `CheckpointError`.

Do not use `TorchDispatchMode` as the solution. It can disable or perturb
compile behavior enough to hide the real problem. Use it only temporarily to
trace what got saved for backward.

## Validation

Focused route-map test:

```bash
pytest -q src/test/nn/moe/v2/rowwise_route_maps_test.py
```

Result:

```text
2 passed
```

Quick syntax check:

```bash
python -m py_compile \
  src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py \
  src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_helpers.py \
  src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_wave.py \
  src/olmo_core/nn/moe/v2/ep_no_sync_tma_ibgda.py \
  src/olmo_core/nn/moe/v2/ep_wave.py \
  src/olmo_core/nn/moe/v2/shared_experts.py \
  src/olmo_core/nn/ddp/model.py \
  src/olmo_core/train/train_module/transformer/ddp_train_module.py
```

Reduced 8-rank validation used:

```text
OLMOE3_TESTRUN_SEQUENCE_LENGTH=512
OLMOE3_TESTRUN_NUM_LAYERS=2
OLMOE3_TESTRUN_MAX_DURATION=65536
OLMOE3_TESTRUN_DATA_NUM_WORKERS=0
OLMO_CHECKPOINT_METADATA_DEBUG=1
OLMO_CHECKPOINT_METADATA_DEBUG_RANKS=0
```

The run reached:

```text
Applied torch.compile() to the model
Dry-run complete
```

Log scan found no:

```text
CheckpointError
OLMO_CHECKPOINT_METADATA_DEBUG
InductorError
first_mismatch
sort cannot
_set_lru_cache
```

The run then failed after dry-run at the known data-loader assertion:

```text
assert len(self.dataset) < np.iinfo(np.uint32).max
```

with dataset size:

```text
11584132128
```

That failure is separate from rowwise compile + recompute.

## Correctness Status

Validated:

- The argsort-free route-map builder matches a reference implementation on
  CPU/CUDA for the focused test.
- The original checkpoint metadata mismatch is gone for the reduced 8-rank
  compiled recompute rowwise NVSHMEM repro.
- `build_rowwise_route_maps()` remains in the compiled path.
- Detached rowwise transport metrics are the only suppressed behavior for
  checkpointed compiled rowwise blocks; router metrics and aux loss attachment
  remain active.
- `train/block */load imbalance` should not be `nan` from an all-zero
  `batch_size_per_expert`; that happened when router metrics were accidentally
  suppressed together with rowwise transport metrics.

Not fully proven yet:

- Full numerical parity of compiled+recompute rowwise against an eager or
  no-recompute reference over a deterministic small training step.
- Long training stability after the unrelated data-loader uint32 assertion is
  fixed or bypassed.
- TBO rowwise correctness for this specific issue. The validated command uses
  `schedule="normal"`, not TBO.

## Operational Rule

For rowwise NVSHMEM + `torch.compile` + non-reentrant recompute:

```text
Do not use TorchDispatchMode in the production path.
Do not disable compile as the solution.
Keep route-map construction argsort-free.
Keep detached rowwise transport metric accumulation out of checkpointed compiled
blocks, but keep router metrics active for the original checkpointed forward.
Treat Inductor reorder/buffer-reuse disablement as a PyTorch compiler
workaround, not as the rowwise root cause.
```
