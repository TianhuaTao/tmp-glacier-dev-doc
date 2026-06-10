# MoE Checkpoint Saving: FP8 Memory And Topology Portability

Date: 2026-05-11

Last updated: 2026-05-12

## Scope

This note documents the current MoE checkpoint save/load architecture in
OLMo-core, the FP8 save-time OOM we saw on `OLMoE3-dev-260429-xl001`, and the
design change needed to make MoE checkpoints portable across DP, EP, and PP
topologies without a save/load memory spike.

## 2026-05-12 status

The immediate FP8 checkpoint-save OOM has been addressed in the working tree.

The fix is not just `torch.cuda.empty_cache()`. Emptying the cache only lowers
post-save reserved memory. The actual fix removes the save-time GPU
materialization/reallocation pattern for EP optimizer state in the normal
checkpoint path:

1. EP optimizer states are now exposed to DCP as checkpoint-view DTensors over
   the existing live local optimizer storage.
2. The save path no longer has an `ep_dp == 1` shortcut. The same checkpoint
   view is used for `ep_dp >= 1`, `ep_mp >= 1`, and PP slices.
3. The checkpoint view is a flat logical tensor over a cached checkpoint mesh
   with dimensions `("ep_mp", "ep_dp")`.
4. For EP-DP-sharded states, placements are `[Shard(0), Shard(0)]`.
5. For EP-DP-replicated states, placements are `[Shard(0), Replicate()]`.
6. `state_dict()` now preserves live optimizer storage when the checkpoint
   DTensor local shard aliases the live local shard. This avoids the old
   free/reallocate restore cycle.
7. `load_state_dict()` recognizes the checkpoint-view layout and either no-ops
   when storage is shared or copies the local shard directly. The old
   `full_tensor()` fallback remains only for legacy or unexpected checkpoint
   layouts.
8. Checkpoint-level CUDA memory logging was added around trainer checkpoint
   save so the logs capture current memory, save-time peaks, allocation retry
   deltas, OOM deltas, and max-across-ranks values.

Validation from `/workspace/tmp/save.log` after the fix:

```text
before save:
  max allocated     = 93.1 GiB
  max reserved      = 121.4 GiB
  max device_used   = 131.8 GiB

after save:
  max current reserved = 101.2 GiB
  max peak_allocated   = 93.1 GiB
  max peak_reserved    = 121.4 GiB
  alloc_retries_delta  = 0
  ooms_delta           = 0
```

So the latest controlled FP8 run did not hide a ~170 GiB save-time peak. The
peak counter was reset immediately before checkpointing and reported immediately
after checkpointing. The save interval peaked at the same reserved memory that
already existed before the save.

The target property is stronger than "the same run can resume":

```text
save with topology A
load with any compatible topology B
```

where topology changes include:

- different dense data parallel degree
- different expert parallel degree, for example EP8 -> EP4
- EP -> no EP, for example EP8 -> EP1
- no EP -> EP
- different pipeline parallel degree, assuming model layer names and model
  config are compatible

The checkpoint layout does not need to be physically identical for every save.
It can include metadata that says how the saved data is sharded. What matters is
that the loader has enough logical metadata to reconstruct the local state for
its current topology, without first materializing giant expert tensors on GPU.

## Terms

```text
dense DP
    The normal data parallel mesh used by dense parameters. In code this is
    usually `dense_mesh["dp"]` or `self.dp_mesh`.

PP
    Pipeline parallel mesh dimension. In the current mesh builder this is the
    first dimension in both dense and MoE meshes when PP is enabled.

EP_MP
    Expert model parallel dimension. Routed expert weights are sharded across
    this dimension. If there are 64 experts and EP_MP=8, each EP_MP rank owns
    8 experts.

EP_DP
    Expert data parallel dimension. Expert shards are replicated across EP_DP.
    Gradients and optimizer states for expert parameters are reduced or sharded
    across this dimension.

logical tensor
    The topology-neutral tensor for one model or optimizer state. For an expert
    weight, the logical tensor contains all experts in canonical expert order.

physical local shard
    The tensor actually resident on one rank during training.

checkpoint chunk
    A persisted slice of a logical tensor with recorded logical offsets and
    sizes.
```

## Current architecture

### Top-level checkpoint save

The top-level `Checkpointer.save()` in
`OLMo-core/src/olmo_core/train/checkpoint.py` writes two mostly independent
parts:

1. Trainer state under `train/`.
2. Model and optimizer state under `model_and_optim/`.

For MoE training modules, `Checkpointer.save()` calls
`MoEV2TransformerTrainModule.save_state_dict_direct()` instead of the generic
`train_module.state_dict()` path.

The MoE direct save path is:

```text
MoEV2TransformerTrainModule.save_state_dict_direct()
  optim.state_dict()
  torch.distributed.checkpoint.save(...)
  optim.load_state_dict(state_dict, reset_optimizer_moments_on_load=False)
  torch.cuda.empty_cache()
```

The important detail is that `optim.state_dict()` is not just a read-only
operation for EP optimizer state. It converts live EP optimizer shards into
checkpoint tensors. In the legacy path this also freed the live local EP
optimizer storage, forcing `optim.load_state_dict()` to restore the storage
after DCP finished writing. In the current checkpoint-view path,
`optim.state_dict()` preserves the live storage when the checkpoint tensor
aliases it, so restore-back is usually a no-op for those states.

### Mesh layout

`MoEV2TransformerTrainModule._build_world_mesh()` builds two meshes:

```text
dense mesh: (pp?, dp, cp?)
moe mesh:   (pp?, ep_dp, ep_mp)
```

When PP is enabled, the PP dimension is first in both meshes. With CP enabled,
the dense `dp x cp` pool is folded before building the MoE mesh. Then:

```text
folded_dp_cp_world_size = dense_dp_world_size * cp_world_size
ep_dp_world_size = folded_dp_cp_world_size / ep.degree
ep_mp_world_size = ep.degree
```

Routed experts use `apply_ep()` in
`OLMo-core/src/olmo_core/nn/moe/v2/routed_experts.py`, which shards expert
dimension 0 across `ep_mp` and replicates across `ep_dp`.

### Optimizer state

`MoEFusedV2Optimizer` owns the optimizer states, including:

```text
<param>.main
<param>.exp_avg
<param>.exp_avg_sq
<param>.step
```

Muon parameters use a different suffix set:

```text
<param>.main
<param>.muon_momentum
<param>.step
```

Dense parameters already live in the dense DP layout expected by the checkpoint
writer. Expert parameters live in EP layout and need conversion.

For `param_group["pg"] == "ep_dp"`, `MoEFusedV2Optimizer.state_dict()` calls:

```text
_ep_dp_state_to_checkpoint(live_state_dt)
```

for every non-`step` state. In the legacy/non-aliasing path it replaces the
live local tensor with an empty local tensor while preserving the DTensor
metadata:

```text
self.states[state_key] = DTensor.from_local(empty_local, ...)
```

This is why save still calls `optim.load_state_dict(...)` afterward. In the
checkpoint-view path, the load-back code detects shared storage and returns
without allocating a replacement tensor.

### Legacy EP save conversion

The intended checkpoint representation for EP states was a canonical flat
logical tensor sharded over dense DP.

Before the 2026-05-12 working-tree fix, the general save path was:

```text
live EP local shard
  -> DTensor over (ep_dp, ep_mp)
  -> full_tensor()
  -> flatten
  -> distribute over dense DP
  -> DCP writes dense-DP shards
```

In code, the expensive part is this pattern in
`MoEFusedV2Optimizer._ep_dp_state_to_checkpoint()`:

```python
state_dt_for_save = DTensor.from_local(
    state_local.unsqueeze(0),
    device_mesh=self.moe_mesh["ep_dp", "ep_mp"],
    placements=[combined_ep_dp_placement, Shard(0)],
)
state_dt_for_save = state_dt_for_save.full_tensor().reshape(-1)
return self._distribute_tensor(state_dt_for_save, self.dp_mesh, force_shard=True)
```

This format intent was reasonable: the checkpoint was not supposed to be tied
to the EP topology that wrote it. The implementation was the problem: it
constructed the full logical expert tensor on GPU as an intermediate.

The current working-tree save path no longer uses this GPU `full_tensor()` path
for normal EP optimizer-state checkpointing. It emits a checkpoint-view DTensor
whose local shard is the live local optimizer tensor.

### EP load conversion

The current load path uses DCP to load checkpoint tensors into the optimizer's
requested state dict, then calls:

```text
MoEFusedV2Optimizer.load_state_dict()
```

For EP states, it calls `_load_ep_dp_state_from_checkpoint()`.

For legacy/non-view checkpoint tensors, the fallback load path is still:

```text
checkpoint dense-DP shard
  -> full_tensor()
  -> EP_MP slice
  -> EP_DP slice if needed
  -> copy into current live local state
```

For checkpoint-view tensors, the current load path avoids this fallback. It
checks that the checkpoint tensor has the expected checkpoint mesh, placements,
and logical size. If the checkpoint local shard shares storage with the live
optimizer state, restore-back is a no-op. If it has the exact required local
shape but does not share storage, restore-back is a direct local copy.

The older short-term fix also changed the legacy fallback's final restore step
to slice directly with `narrow_tensor()` instead of wrapping the slice with
`distribute_tensor()`. That avoids one extra local expert-shard allocation when
the fallback is used.

## What went wrong in the FP8 run

The original FP8 run OOMed while saving the checkpoint, not during normal
forward/backward training.

Observed behavior from the logs:

- steady training memory was already close to the GPU limit
- FP8 added persistent cache/storage pressure, about 9.8 GiB in the observed
  run
- checkpoint save temporarily raised memory much higher than steady training
- the first hard OOM happened while restoring optimizer state after save, on an
  allocation of about 1.75 GiB

After the direct restore-back slicing patch, the controlled one-node run no
longer crashed. However, reserved memory still appeared to jump substantially
during checkpoint save, so we added checkpoint-specific peak instrumentation to
distinguish a real save-time peak from post-save cache behavior.

The important conclusion:

```text
torch.cuda.empty_cache() can return cached blocks after the save, but it does
not solve the active-memory peak during conversion.
```

The original production OOM came from the EP conversion/restore design,
including `full_tensor()` on EP optimizer states in the legacy path. The
controlled one-node run after the first patch pointed to a second issue: the
save path still emptied and restored live optimizer storage even when the
checkpoint DTensor already aliased that storage.

After the checkpoint-view save path and alias-preserving `state_dict()` change,
the latest FP8 controlled run showed no extra checkpoint peak:

```text
max peak_reserved during save = 121.4 GiB
max reserved before save      = 121.4 GiB
alloc_retries_delta           = 0
ooms_delta                    = 0
```

### Why this showed up with FP8

The FP8 run does not appear to add a new large checkpoint payload. The optimizer
still checkpoints logical `.main`, `.exp_avg`, `.exp_avg_sq`, and `step` states.
FP8 expert RHS caches are runtime-derived tensors and are not checkpointed as
optimizer states.

FP8 changes the memory behavior around the checkpoint:

- `FP8WeightStore` keeps persistent prequantized RHS caches for forward and
  dgrad.
- The BF16 expert anchor storage may be released after the caches are built, so
  the FP8 caches become the runtime model storage for those expert weights.
- `_copy_main_param_to_mxfp8_weight()` can gather a sharded FP32 main parameter,
  cast it to BF16, and rebuild FP8 caches. This is a large transient path that
  BF16-only training does not execute.
- The old save path created a checkpoint DTensor for EP states, emptied the live
  optimizer state storage, then called `optim.load_state_dict()` to restore that
  storage after DCP finished writing.

When the checkpoint DTensor aliases the live optimizer state shard, emptying
`self.states[...]` is unnecessary: the checkpoint payload already points at the
live tensor. Keeping the live storage avoids the free/reallocate cycle during
save. That matters more with FP8 because the persistent FP8 caches leave less
allocator slack and make restore-back allocations more likely to trigger
allocator growth or retries.

## Current working-tree patch

The working tree no longer has an `ep_dp == 1` checkpoint fast path. Instead,
EP optimizer states are exposed to DCP as checkpoint-view DTensors over the
existing live local storage.

The checkpoint view uses the current PP slice of the MoE mesh. PyTorch
`DeviceMesh.__getitem__` only allows mesh dimensions to be sliced in ascending
order, so the implementation first takes the valid submesh:

```text
moe_mesh["ep_dp", "ep_mp"]
```

then builds a cached checkpoint-only mesh from its transposed CPU rank grid:

```text
checkpoint_mesh mesh_dim_names = ("ep_mp", "ep_dp")
```

For an EP-DP-sharded optimizer state, the flat checkpoint tensor uses:

```text
placements = [Shard(0), Shard(0)]
global_numel = local_numel * ep_mp_world_size * ep_dp_world_size
```

For an EP-DP-replicated optimizer state, the flat checkpoint tensor uses:

```text
placements = [Shard(0), Replicate()]
global_numel = local_numel * ep_mp_world_size
```

This makes the logical checkpoint offset:

```text
logical_offset = (ep_mp_rank * ep_dp_world_size + ep_dp_rank) * local_numel
```

for sharded EP-DP states. For replicated EP-DP states, all EP-DP ranks for the
same EP-MP shard produce the same logical offset, and DCP deduplication keeps a
single copy.

Compatibility of the current patch:

| Case | Behavior |
| --- | --- |
| `ep_dp >= 1`, sharded state | Saves local storage directly as a logical checkpoint chunk. No EP gather. |
| `ep_dp >= 1`, replicated state | Saves one logical EP-MP chunk, with duplicate EP-DP copies deduped by DCP. |
| `ep_mp == 1` / no effective EP | Degenerates to a single EP-MP shard and still uses the same checkpoint-view path. |
| `PP > 1` | Uses the current PP slice of the MoE mesh; PP rank IDs are not part of checkpoint keys. |
| Save/load with different EP degrees | Intended to work through DCP chunk intersection against the current checkpoint-view target; needs matrix testing. |

This is still not the final logical chunk manifest design, but it removes the
`ep_dp == 1` topology assumption and removes the save-time `full_tensor()` path
for EP optimizer states that can be represented as flat checkpoint chunks.

## Requirements for the real design

The checkpoint system should satisfy these invariants:

1. A checkpoint is defined in logical model coordinates, not in the physical
   rank coordinates of the save job.
2. Every tensor has a global logical shape, dtype, and canonical element order.
3. Every saved chunk records logical offsets and sizes.
4. Save and load never need to materialize the full logical expert tensor on
   GPU.
5. EP optimizer state and expert model parameters use the same logical order.
6. PP affects which layers a rank owns, not the logical identity of a tensor.
7. Small replicated states such as `step` and rolling skip-step statistics are
   explicitly identified as replicated or scalar metadata.
8. The loader can map from saved chunks to the local physical shard required by
   the current topology.

The key distinction:

```text
Logical checkpoint format should be topology-neutral.
Physical file chunks may be topology-specific, as long as metadata describes
their logical coordinates.
```

## Recommended redesign

Keep the high-level checkpoint contract topology-neutral, but replace the EP
optimizer conversion implementation.

Do not make the primary checkpoint format "whatever EP layout saved it". That
would avoid the save gather, but it pushes complexity into every future load
case and makes layout compatibility harder to reason about.

Instead, save logical chunks.

### Proposed save path

For every EP state tensor:

```text
live local EP shard
  -> compute its logical tensor coordinates
  -> expose one or more checkpoint chunks with logical offsets
  -> DCP/custom writer writes those chunks
```

No rank should run:

```text
full_tensor() over EP_MP or EP_DP
```

for a large expert optimizer state.

A conceptual API:

```python
@dataclass
class LogicalChunk:
    key: str
    tensor: torch.Tensor
    global_shape: tuple[int, ...]
    offset: tuple[int, ...]
    size: tuple[int, ...]
    dtype: torch.dtype
    layout: str


def local_ep_state_to_logical_chunks(
    state_key: str,
    live_state_dt: DTensor,
) -> Iterable[LogicalChunk]:
    ...
```

For the current flattened optimizer states, this can begin as 1D chunks:

```text
global_shape = (logical_numel,)
offset       = (logical_start,)
size         = (local_numel,)
```

The more explicit future representation would retain structured expert shapes,
for example:

```text
(num_experts, hidden, d_model)
```

or:

```text
(num_experts, 2 * hidden, d_model)
```

The structured shape makes topology conversion and validation easier, but it
requires more metadata and a careful migration path from existing flat
checkpoints.

### Proposed load path

For every EP state tensor needed by the current topology:

```text
target local EP shard
  -> compute logical coordinates needed by this rank
  -> read intersecting checkpoint chunks
  -> copy/rechunk into target local storage
```

A conceptual API:

```python
def logical_chunks_to_local_ep_state(
    state_key: str,
    target_state_dt: DTensor,
    reader: CheckpointChunkReader,
) -> None:
    ...
```

The loader should support:

```text
saved EP8 -> load EP4
saved EP8 -> load EP1/no EP
saved EP1/no EP -> load EP8
saved EP with ep_dp=1 -> load EP with ep_dp>1
saved EP with ep_dp>1 -> load EP with ep_dp=1
```

The same logic should apply to model main parameters and optimizer moments.

### Metadata

Each logical tensor should have metadata like:

```json
{
  "format": "olmo_moe_logical_chunks",
  "version": 1,
  "key": "layers.12.mlp.experts.w_up_gate.main",
  "kind": "optimizer_state",
  "state_suffix": "main",
  "dtype": "float32",
  "logical_shape": [64, 8192, 4096],
  "logical_order": "expert_major",
  "chunk_shape": [8, 8192, 4096],
  "chunks": [
    {
      "rank": 17,
      "offset": [16, 0, 0],
      "size": [8, 8192, 4096],
      "path": "..."
    }
  ]
}
```

The exact file structure can still be DCP-compatible. The critical part is that
chunks are addressed by logical tensor coordinates.

### DCP integration options

There are three plausible implementation routes.

#### Option A: DCP planner with logical chunks

Teach the MoE save/load path to present EP states to DCP as logical chunks,
probably by using a custom planner or by constructing objects that DCP already
understands as sharded tensor chunks.

Pros:

- keeps the existing DCP writer/reader and remote filesystem behavior
- likely preserves `.metadata` compatibility
- easier to compose with dense DP tensors

Cons:

- depends on how much control DCP exposes for non-standard chunk placement
- may require careful planner work for irregular chunks

This is the preferred direction if DCP can represent the needed chunks without
forcing a `full_tensor()` materialization.

#### Option B: custom EP optimizer chunk writer

Keep DCP for normal dense tensors, but write EP optimizer states with a custom
MoE chunk manifest and file writer.

Pros:

- full control over chunking and streaming
- simple mental model for EP states
- no need to fight DCP planner assumptions

Cons:

- more custom checkpoint code
- need careful atomicity and remote filesystem behavior
- DCP metadata and MoE metadata need to be kept consistent

This is the fallback if DCP cannot do the desired chunk-level mapping cleanly.

#### Option C: save physical EP layout plus topology metadata

Each rank writes exactly its live physical EP shard and records the save mesh.
The loader converts from the saved physical mesh to the current physical mesh.

Pros:

- minimal save-time GPU memory
- fastest to write in the common case

Cons:

- every load path becomes a topology-to-topology conversion
- old rank ordering and mesh-shape details become part of the checkpoint ABI
- EP -> no EP and no EP -> EP need extra scatter/gather logic anyway
- harder to validate and reason about across PP changes

This is not recommended as the primary design. It is acceptable only if the
metadata still exposes logical coordinates for each physical chunk, which makes
it equivalent to the logical chunk design.

## PP considerations

PP should be treated as ownership of layers at runtime, not as part of the
logical tensor identity.

For a portable checkpoint:

- key names must identify global model layers and parameters
- checkpoint metadata must contain all layers across all PP ranks
- a loader with a different PP degree requests only the keys owned by its local
  model parts
- DCP or the custom reader supplies those keys from the global checkpoint

This is already close to how the current direct load works: each rank builds the
state dict for its local model parts, and DCP loads the requested keys from the
checkpoint metadata.

The design should avoid putting PP rank IDs in tensor keys. PP rank IDs are
physical save-job coordinates and should not be required to interpret the
checkpoint.

## Why `ep_dp > 1` is the important hard case

With `ep_dp > 1`, each expert shard is also partitioned or replicated across an
additional EP data-parallel dimension. The checkpoint writer must place each
local shard at the right logical offset across both EP-MP and EP-DP.

The old implementation did this by building the full logical tensor and then
resharding it. The working-tree patch now computes this directly:

```text
(ep_dp rank, ep_mp rank, local index)
  -> logical offset
  -> checkpoint chunk
```

and, on load:

```text
target logical offset
  -> source chunk intersection
  -> local destination slice
```

This is the core rechunking problem. The current checkpoint-view patch solves
the save-side offset mapping without an EP gather. The remaining work is to
prove the load-side DCP rechunking matrix across EP degree changes and EP -> no
EP / no EP -> EP.

## Implementation plan

### Phase 0: stabilize current runs

Status: done for the immediate FP8 save OOM.

Keep the checkpoint-view save path and direct restore-back slicing. The trainer
now logs checkpoint-level CUDA memory around save:

- current allocated/reserved memory before save
- CUDA driver `device_used` before save
- current allocated/reserved memory after save
- save-time peak allocated/reserved memory
- allocation retry and OOM deltas during save
- rank-0 local values and max-across-ranks values

This instrumentation proved that the latest controlled FP8 run did not have a
hidden checkpoint-save peak above the pre-save reserved memory.

Optional follow-up instrumentation, if another topology shows pressure, is to
log per-state conversion sizes for the largest expert tensors.

### Phase 1: define logical chunk metadata

Add a small internal representation for logical checkpoint chunks. This can live
near `MoEFusedV2Optimizer` first, then move to a checkpoint utility module once
stable.

Minimum fields:

```text
key
logical_shape
logical_offset
logical_size
dtype
source local tensor view
```

For the first version, 1D flat logical chunks are enough if we document the
canonical flatten order. Structured expert shapes are better long term.

### Phase 2: save EP states without `full_tensor()`

Complete and test `_ep_dp_state_to_checkpoint()` as the general path.

The save code should:

1. Take the live local EP state.
2. Compute the logical flat offset for this rank's shard.
3. Emit one or more logical chunks.
4. Let the writer persist those chunks.

There should be no large GPU allocation proportional to the full expert tensor.

### Phase 3: load and rechunk EP states

Replace `_load_ep_dp_state_from_checkpoint()` for the general path.

The new load code should:

1. Compute the logical region needed by the current local EP state.
2. Read all saved chunks intersecting that region.
3. Copy each intersection into the local destination tensor.
4. Use CPU staging if needed to avoid GPU all-gather peaks.

The loader should not assume the save topology matches the load topology.

### Phase 4: make model parameter and optimizer-state paths consistent

The `.main` optimizer state is also the source for model parameters after load.
The same logical chunk machinery should apply to:

- expert model parameters in eval/model-only load
- optimizer `.main`
- optimizer moments
- Muon momentum

Small scalar-like state can remain replicated or byte-encoded.

### Phase 5: test matrix

Add integration tests that save with one topology and load with another:

| Save | Load | Expected |
| --- | --- | --- |
| no EP | no EP | baseline |
| EP8, `ep_dp=1` | EP8, `ep_dp=1` | same-topology resume |
| EP8 | EP4 | expert reshards correctly |
| EP8 | no EP / EP1 | all experts reconstructed |
| no EP / EP1 | EP8 | experts are sharded correctly |
| `ep_dp>1` | `ep_dp=1` | EP-DP rechunk works |
| `ep_dp=1` | `ep_dp>1` | EP-DP rechunk works |
| PP1 | PP>1 | layers requested by new PP ranks load |
| PP>1 | PP1 | all layers load on one PP stage |
| FP8 on | FP8 on | no save-time GPU peak regression |
| BF16 | FP8 eval/load where supported | model weights load or fail clearly |

For correctness, compare loaded logical tensors against a reference topology for
a small model. For memory, assert that save/load does not allocate a full expert
state tensor on GPU.

### Phase 6: deprecate unsafe fallback

Once logical chunk save/load is covered, remove or heavily guard the current
general `full_tensor()` fallback. A debug environment variable is fine for
emergency compatibility, but production checkpointing should not silently use a
path that can OOM at scale.

## Backward compatibility

Existing checkpoints likely use the current DCP metadata and flat dense-DP
logical tensors. The new loader should support those checkpoints at least long
enough for migration.

Recommended behavior:

- If the checkpoint has new MoE logical chunk metadata, use the new rechunking
  loader.
- Else, use the legacy DCP load path.
- For legacy load into a memory-tight topology, document that the old full
  materialization path may still be used.

New saves should write the new metadata once the implementation is stable.

## Open questions

1. Can DCP's planner represent the exact logical chunks we need for EP states,
   or do we need a small custom chunk manifest for MoE optimizer tensors?
2. Should new metadata store flat logical shapes or structured expert shapes?
3. How much CPU staging is acceptable during save/load?
4. Should model weights and optimizer state be separable so eval-only/model-only
   loads can avoid optimizer metadata entirely?
5. How much existing checkpoint compatibility do we need after the new format is
   deployed?
6. Do FP8 weight stores need extra metadata for caches, or should caches always
   be regenerated from logical BF16/FP32 main weights after load?

## Recommendation

We should redo the EP checkpoint conversion path, not the entire checkpoint
concept.

The current topology-neutral checkpoint intent is correct. The bad part is that
the conversion to and from that representation currently uses GPU
`full_tensor()` intermediates. That is why FP8 exposed the OOM: FP8 changed the
steady-state memory budget, and the checkpoint path still had large hidden
peaks.

The long-term design should save and load topology-neutral logical chunks with
explicit offsets. That gives us:

- save with any DP/EP/PP topology
- load with any compatible DP/EP/PP topology
- no full expert optimizer tensor materialization on GPU
- a clear migration path from the current flat logical DCP checkpoints

The checkpoint-view patch is useful as an incremental implementation because it
removes the `ep_dp == 1` assumption and avoids save-time EP gathers. It should
still be validated against the full topology matrix before we treat it as the
final architecture.
