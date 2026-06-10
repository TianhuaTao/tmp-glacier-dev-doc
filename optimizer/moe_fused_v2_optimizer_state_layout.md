# MoE Fused V2 Optimizer State Layout

Date: 2026-05-12

## Scope

This note documents the state layout expected by
`MoEFusedV2Optimizer`, how parameter groups are split across DP and EP-DP, what
the optimizer `states` dictionary contains, and how those states are saved.

Main code path:

- `OLMo-core/src/olmo_core/optim/moe_optimizer.py`

Related notes:

- `dev_notes/ddp/multigroup_ddp_backend.md`
- `dev_notes/checkpointing/moe_fp8_save_memory_and_topology_portability.md`

## Parameter Groups

`MoEFusedV2OptimizerConfig.build()` creates two logical families of optimizer
groups:

```text
pg = "dp"
    Dense/non-EP parameters. These use the dense DP optimizer mesh. When CP is
    enabled, dense gradients have already been synchronized over the dense
    DP x CP process group before optimizer intake.

pg = "ep_dp"
    Parameters owned by modules marked `_ep_sharded=True`, including enabled
    FP8 weight stores exposed by those modules. These use the EP-DP mesh.
```

The grouping flow is:

```text
build_groups(model_parts)
  -> collect normal trainable parameters
  -> include enabled FP8 weight stores from named_fp8_weight_stores()
  -> apply group_overrides

_collect_ep_param_ids(model_parts)
  -> find params under `_ep_sharded` modules
  -> include enabled FP8 weight stores under those modules

build()
  -> dense params get pg="dp"
  -> EP params get pg="ep_dp"
  -> concatenate dense groups then EP groups
```

Group order matters for stable logging and packing. The default group is kept
first inside each DP/EP partition.

## Meshes

The optimizer expects the train module to provide:

```text
dense mesh: (pp?, dp, cp?)
moe mesh:   (pp?, ep_dp, ep_mp)
```

Inside the optimizer:

```text
dp_mesh    = dense_mesh["dp"]
ep_dp_mesh = moe_mesh["ep_dp"]
ep_mp_mesh = moe_mesh["ep_mp"]
```

`pg="dp"` states live on `dp_mesh`. CP is currently a dense parameter
synchronization axis, not a dense optimizer-state sharding axis, so dense
optimizer states are duplicated across CP ranks.

`pg="ep_dp"` states live on `ep_dp_mesh`. The local model parameter is already
an EP-MP shard, so the optimizer state for that parameter covers only that
rank's logical expert shard. With CP, the train module folds dense DP x CP into
`ep_dp x ep_mp`, so expert optimizer scaling still accounts for the full folded
pool. The `ep_mp` dimension is accounted for when saving, loading, norming, and
copying the full logical expert state.

## State Keys

The optimizer stores all persistent optimizer state in:

```python
self.states: OrderedDict[str, DTensor]
```

Keys are string paths:

```text
<param_name>.main
<param_name>.exp_avg
<param_name>.exp_avg_sq
<param_name>.step
```

For parameters using Muon:

```text
<param_name>.main
<param_name>.muon_momentum
<param_name>.step
```

`_state_suffixes_for_param()` chooses the suffix set based on whether the
param's optimizer group requested Muon and the param has rank >= 2. Rank-0/1
params in Muon groups fall back to AdamW states.

## What Each State Means

`main`
    The optimizer's authoritative fp32 main parameter. If model params are BF16,
    the optimizer maintains this separately and copies it back to the model
    after each step. If model params are already fp32, this wraps the model
    storage as a replicated DTensor.

`exp_avg`
    AdamW first moment. It is allocated with `states_dtype`, currently fp32.

`exp_avg_sq`
    AdamW second moment. It is allocated with `states_dtype`, currently fp32.

`muon_momentum`
    Muon momentum buffer for params using Muon. It replaces the AdamW
    `exp_avg`/`exp_avg_sq` pair for that param.

`step`
    Per-parameter step counter. This is a scalar fp32 DTensor replicated across
    the param's optimizer mesh.

`main_grad`
    Not part of `self.states`. This is a temporary per-step dictionary:

    ```python
    self.main_grad[name] = ...
    ```

    It holds reduced/copied gradients in the same local layout as
    `<name>.main`, then is cleared after `_step_foreach()`.

Rolling loss/grad-norm history is stored in checkpoint state dicts under:

```text
__moe_optimizer_losses__
__moe_optimizer_grad_norms__
```

Those entries are metadata, not DTensor optimizer states.

## Tensor Shape Convention

Every tensor state except `step` is stored as a flat 1D logical tensor:

```text
shape = (param.numel(),)
```

This applies to dense params, EP params, and FP8 logical weight stores.

Flattening is important because the optimizer's sharding decision is by flat
element count, and the update kernels operate on local flat views.

## Sharding Rule

`_distribute_tensor()` chooses placements for non-step states:

```text
if use_distributed
and num_elements >= do_not_shard_tensor_smaller_than
and num_elements % mesh_size == 0:
    placements = [Shard(0)]
else:
    placements = [Replicate()]
```

The default threshold is:

```text
do_not_shard_tensor_smaller_than = 4096
```

`step` is always:

```text
placements = [Replicate()]
shape = ()
```

This means small moment buffers can be replicated even in distributed optimizer
mode. Large state tensors are sharded along their flat dimension over the
group's one-dimensional mesh.

## Future Design: Concatenate Then Shard

The current per-tensor sharding rule is simple and pleasant to reason about, but
it has an important downside:

```text
num_elements % mesh_size != 0
  -> state is replicated
```

That means sharding depends on every individual parameter's flattened length
being divisible by the DP or EP-DP world size. This can bite us when:

- DP or EP-DP rank count is large.
- CP is enabled and future optimizer-state sharding wants to include CP instead
  of duplicating dense optimizer states across CP ranks.
- Hidden dimensions or expert dimensions have unusual sizes.
- FP8 logical stores introduce shapes that are not friendly multiples of the
  optimizer mesh size.
- A few large non-divisible tensors silently become replicated and dominate
  optimizer memory.

A future optimizer layout should consider the Megatron-LM-style approach:

```text
stable ordered params for one optimizer mesh
  -> flatten each param
  -> concatenate all flattened params into one logical optimizer buffer
  -> pad the total buffer to mesh_size
  -> shard the concatenated buffer evenly across ranks
  -> make each owned param/state slice a view into that local shard
```

This changes the divisibility requirement from "each tensor must divide evenly"
to "the total concatenated buffer can be padded to divide evenly". Individual
parameters may span shard boundaries, and a rank may own only a slice of a
parameter. That is more complicated than the current DTensor-per-state design,
but it avoids pathological replication when tensor shapes are awkward.

The stale file below appears to be prior art for this idea:

```text
OLMo-core/src/olmo_core/optim/moe_optimizer_old.py
```

It builds stable per-tag concatenation layouts, computes equal padded shard
ranges, creates owned views into flat `main`/`exp_avg`/`exp_avg_sq` buffers,
reduce-scatters gradients into those flat shards, and saves per-tag flat
DTensors. Treat it as an old sketch to mine for algorithms, not as code to
reuse directly. It predates the current FP8 weight-store contract, Muon states,
the current checkpoint-view layout, and the latest EP topology portability
requirements.

Open design questions for a real version:

- Do we keep separate concatenated buffers for `pg="dp"` and `pg="ep_dp"`, or
  also split by optimizer algorithm/state suffix?
- How do we represent param slices that cross shard boundaries in a clean
  state-dict format?
- Can DCP save the flat concatenated DTensors plus metadata, then let the loader
  reconstruct per-param views under a different DP/EP/PP topology?
- How do FP8 weight stores expose logical shapes, anchor refresh, and grad sinks
  when only slices of a logical FP8 weight are owned locally?
- How should Muon state, AdamW state, and `step` coexist when different params
  in the same flat buffer need different suffixes?
- Can copy-back to model params be bucketed so it does not require gathering the
  whole concatenated buffer at once?

This is not needed to fix the current FP8 checkpoint save memory issue. It is a
separate memory-scalability improvement for high-DP runs and awkward tensor
shapes.

## Dense DP State Layout

For `pg="dp"`:

```text
device_mesh = dp_mesh
placements  = [Shard(0)] or [Replicate()]
```

The logical tensor is the full dense parameter flattened to 1D. If sharded, each
DP rank owns one flat shard of the optimizer state. If replicated, every DP rank
owns the full tensor.

Checkpoint save does not need special conversion for dense DP states; DCP sees
the same DTensor layout used by the optimizer.

## EP-DP State Layout

For `pg="ep_dp"`:

```text
device_mesh = ep_dp_mesh
placements  = [Shard(0)] or [Replicate()]
```

The logical tensor is **not** the full global expert tensor across all EP-MP
ranks. It is the flattened local EP-MP expert shard for this rank.

In other words:

```text
training-time EP state on one EP-MP rank:
  flat state for this EP-MP shard
  sharded or replicated over EP-DP
```

Across the full MoE mesh, the complete logical expert tensor is represented by:

```text
EP-MP dimension: different expert shards
EP-DP dimension: optimizer sharding/replication for each shard
```

This is why EP state checkpointing has to account for `ep_mp` explicitly even
though live optimizer DTensors only use `ep_dp_mesh`.

## Checkpoint Layout For EP States

For non-`step` EP-DP states, `state_dict()` converts the live EP-DP DTensor into
a checkpoint-view DTensor:

```text
checkpoint mesh dims = ("ep_mp", "ep_dp")
checkpoint global shape = (live_state.numel() * ep_mp_world_size,)
```

The checkpoint mesh is built by taking `moe_mesh["ep_dp", "ep_mp"]` and
transposing it so the mesh dimensions are:

```text
("ep_mp", "ep_dp")
```

Placements depend on the live EP-DP placement:

```text
live [Shard(0)]      -> checkpoint [Shard(0), Shard(0)]
live [Replicate()]   -> checkpoint [Shard(0), Replicate()]
```

The first `Shard(0)` over `ep_mp` orders chunks by logical expert shard. The
second placement preserves whether the state was sharded or replicated over
EP-DP.

This layout gives a topology-neutral flat checkpoint tensor without gathering
all EP-MP shards onto one GPU during save.

`step` is saved directly as its live replicated scalar DTensor.

## Loading EP States

`load_state_dict()` handles EP states by suffix:

- moment states can be omitted or reset to zero when
  `reset_optimizer_moments_on_load=True`
- `main` must be loaded unless reset behavior is explicitly handling it
- `step` copies from the checkpoint scalar if present

For non-step EP-DP states:

```text
_load_ep_dp_state_from_checkpoint()
  -> recognize checkpoint-view layout
  -> if local storage already aliases live storage, no-op
  -> else copy the local checkpoint shard directly when possible
  -> fallback: full_tensor(), then narrow by ep_mp and ep_dp
```

The fallback is for legacy or unexpected layouts. The normal path should avoid
materializing a full expert tensor on GPU.

## Gradient Intake

The optimizer expects gradients to come from the model/DDP side in one of two
forms:

```text
model_has_grad_accum_fp32_buffer = True
    normal params: param._main_grad_fp32
    FP8 weight stores: weight.main_grad_fp32

model_has_grad_accum_fp32_buffer = False
    normal params: param.grad
    FP8 weight stores: weight.grad_bf16
```

When `MultiGroupDistributedDataParallel` is used, the optimizer detects that
and expects the FP32 accumulation-buffer contract.

`_reduce_scatter_model_grads()`
    Used when DDP has not already all-reduced model grads. It reduce-scatters
    sharded states or all-reduces replicated states over the group's process
    group, then divides by dense DP world size.

`_copy_model_grads_to_main_grads()`
    Used when DDP already all-reduced model grads. It narrows the local model
    grad into the same local layout as `main`. For EP-DP params it additionally
    divides by `ep_mp_world_size`. `MultiGroupDistributedDataParallel` has
    already averaged expert grads over EP-DP, while local expert compute already
    saw tokens dispatched across EP-MP. The final optimizer `main_grad` scaling
    is therefore `1 / (ep_dp_world_size * ep_mp_world_size)`, which is the dense
    DP scaling.

After the optimizer step:

```text
self.main_grad.clear()
```

The train module, not the optimizer, owns model grad zeroing.

## Parameter Copy-Back

If the model params are BF16, the optimizer maintains fp32 `main` states and
copies them back to model storage after the update.

For replicated states:

```text
param.data <- main.to_local().reshape(param.shape)
```

For sharded states:

```text
all_gather local main shards over the state mesh
reshape/copy into full model param
```

The optimizer also supports flat model param buffers for more efficient
coalesced copy-back.

FP8 weight stores are handled separately:

```text
gather sharded flat main state if needed
reshape to weight.logical_shape
refresh FP8 weight store from bf16 logical weight
refresh rowwise FP8 caches
```

After initialization, FP8-only expert anchor storage can be released, making the
optimizer main state the source of truth for logical expert weights.

## Grad Norm Layout

Gradient norm computation mirrors the state layout:

```text
DP sharded grads
  local norm -> reduce over DP

DP replicated grads
  local norm only

EP-DP sharded grads
  local norm -> reduce over EP-DP
  then reduce combined EP norm over EP-MP

EP-DP replicated grads
  local norm -> combined with EP-DP-sharded norm
  then reduce over EP-MP
```

If PP is enabled, the final total norm is also reduced over the PP group.

## Important Invariants

- Every persistent state key is `<param_name>.<suffix>`.
- All non-step states are flat 1D DTensors.
- `pg="dp"` uses `dp_mesh`; `pg="ep_dp"` uses `ep_dp_mesh`.
- EP live states cover only the local EP-MP expert shard; checkpoints add the
  EP-MP dimension back into the logical flat tensor.
- `step` is always replicated.
- Small states below the sharding threshold are replicated.
- The optimizer does not own model `zero_grad()`. The train module zeros model
  grad buffers so DDP bucket views remain stable.
- FP8 weight stores are optimizer participants when `optimizer_enabled=True`,
  even though they are not normal `torch.nn.Parameter` storage in the usual
  sense.
