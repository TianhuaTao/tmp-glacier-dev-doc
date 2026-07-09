# MoE Multi-Group DDP Backend

Date: 2026-05-12

## Scope

This note documents why MoE V2 training uses
`MultiGroupDistributedDataParallel` instead of PyTorch FSDP, stock DDP, or
`torch.distributed._composable.replicate`, and what contract it has with the
train module, FP8 weight stores, and optimizer.

The main code paths are:

- `OLMo-core/src/olmo_core/nn/parallel/distributed.py`
- `OLMo-core/src/olmo_core/nn/ddp/model.py`
- `OLMo-core/src/olmo_core/nn/ddp/block.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/ddp_train_module.py`
- `OLMo-core/src/olmo_core/optim/moe_optimizer.py`

Related design note:

- `dev_notes/moe/ddp_model_topology_and_slots_design.md`

## Why Not FSDP For MoE

Other parts of OLMo-core use PyTorch FSDP/FSDP2 for dense transformer training.
That is a good default for dense layers because the per-rank compute is large
enough to amortize parameter all-gather, reshard, and related bookkeeping.

MoE is different. Routed expert weights are large in aggregate, but each token
touches only a small subset of experts. The local expert compute per weight
shard is therefore much smaller than in a dense MLP. If expert weights are
FSDP-sharded, the all-gather/reshard overhead can dominate the routed expert
compute. The current code encodes this decision directly:

```text
MoEFusedV2TransformerBlock.apply_fsdp()
  -> NotImplementedError("FSDP is not supported in MoEFusedV2TransformerBlock")
```

For MoE V2, expert parallelism owns expert weight placement, and the DDP layer
only reduces gradients over the appropriate replica groups.

## Why Not Stock DDP

Stock `torch.nn.parallel.DistributedDataParallel` wraps a module with one
process group. MoE V2 needs at least two gradient-reduction domains inside one
model part:

```text
dense parameters
  reduce over dense DP group, or dense DP x CP group when context
  parallelism is enabled

EP-sharded expert parameters
  reduce over EP_DP group
```

The EP_MP dimension is model-parallel: ranks own different expert shards and
must not all-reduce those parameters with each other. The EP_DP dimension is the
replica dimension for a given expert shard and must be reduced.

A single stock DDP process group cannot express this per-parameter choice.
Putting the whole model on the dense DP group would incorrectly reduce expert
shards across ranks that own different experts. Putting the whole model on the
EP_DP group would miss dense replicas outside that EP_DP slice.

Stock DDP also does not give this code enough control over gradient storage and
precision. The MoE path needs FP32 accumulation buffers, optional FP32 reduce,
stable bucket views, and hooks that sync logical FP8 weight-store grads after
bucket reduction.

## Why Not `replicate()`

`torch.distributed._composable.replicate()` is useful for composing DDP-like
behavior with module transforms, but it is still a DDP wrapper underneath. In
pipeline code, using it already requires reaching into hidden state:

```text
_rep.state(submod)._ddp.reducer.prepare_for_backward(...)
```

It can wrap different parts of a model, but that does not neatly solve the MoE
problem:

- Dense and EP-sharded parameters in one MoE part still need different
  reduction groups.
- EP-managed submodules need explicit sync control during PP microbatching.
- The precision policy is not owned by OLMo, so FP32 grad accumulation and FP8
  logical weight-store grad sync are awkward to make reliable.

For this workload, `replicate()` is too indirect. We need a wrapper whose
process-group choice, bucket layout, gradient lifecycle, and precision behavior
are explicit.

## Why Multi-Group DDP Exists

`MultiGroupDistributedDataParallel` is OLMo's MoE-specific DDP backend. It is
designed to preserve DDP's useful semantics while giving OLMo full control over
the parts that matter for MoE:

- per-parameter process group selection
- bucket construction by process group and dtype
- FP32 gradient accumulation buffers
- FP32 or low-precision communication policy
- stable bucket-view gradients for the optimizer
- explicit finalization after PP or microbatch accumulation
- FP8 logical weight-store grad zero/sync hooks

`MoEFusedV2Transformer.apply_dp()` builds it after EP has tagged sharded
modules. The train module may pass explicit process groups. With CP enabled,
the dense group is the flattened dense `dp x cp` group, while expert params use
the folded `ep_dp` group.

The effective process group selector is:

```text
if param belongs to an EP-sharded module:
    process group = explicit expert group or ep_mesh["ep_dp"].get_group()
else:
    process group = explicit dense group or dp_mesh.get_group()
```

When EP is disabled, `epdp_group` falls back to the dense parameter group, so
the same wrapper still works as ordinary single-group DDP or dense DP x CP.

## Init-Sync Policy

`MultiGroupDistributedDataParallel` uses constructor-time `init_sync=True` by
default. That mode verifies parameter shapes across each process group and
broadcasts parameters from group rank 0. For the OLMoDDP train stack,
`OLMoDDPModel.apply_dp()` should keep this enabled in normal runs. It can be
disabled only as an emergency debugging override:

```text
OLMO_DDP_INIT_SYNC=0
```

The OLMoDDP setup order is:

```text
split/apply PP
apply EP and tag EP-sharded params
materialize/init local model-part weights
wrap with MultiGroupDistributedDataParallel
```

Replica equality should be established by deterministic initialization and then
checked/reinforced by DDP init-sync:

- dense replicated params use the same seed across the dense DP group
- EP-sharded expert params use an EP-MP rank-adjusted seed, so replicas inside
  the EP-DP group agree while different EP-MP shards intentionally differ

On 2026-06-18, a 64-node `OLMoE3-dev-260614-m001` startup initially looked
like either a DDP init-sync or async-bookkeeping problem. A later live run with
`OLMO_DDP_INIT_SYNC=0` still stalled before DDP wrapping: faster ranks had
entered high-priority EP-MP process-group creation while slower PP peers were
still inside PP P2P process-group creation. The startup group-creation phases
are now explicitly serialized with world barriers before DDP wrapping.

Keep async bookkeeping enabled unless there is a separate bookkeeping bug. When
debugging DDP init-sync itself, set `OLMO_DDP_DEBUG_INIT_SYNC=1` to log each
process group's shape-verification and broadcast boundary.

This is the right level for OLMoE and Qwen today because both model families
use `MoEFusedV2TransformerBlock` as their MoE block. Nemotron-like hybrid
models put Mamba, attention, and MoE in separate one-operation blocks. For that
case, the DDP wrapper should eventually consume an explicit model topology
manifest instead of relying on `MoEFusedV2Transformer`/block-specific traversal.

The manifest should answer:

```text
which modules are train blocks?
which train blocks contain MoE units?
which parameters are dense replicated params?
which parameters are expert params reduced over EP-DP?
which blocks/units support TBO, EP, rowwise FP8, and PP?
```

That keeps the DDP process-group and bucket contract unchanged while allowing
models with different semantic block shapes to participate.

## Bucket Design

The wrapper builds buckets in reversed parameter order, similar to DDP reduce
order. A bucket boundary is forced when any of these changes:

- process group
- storage dtype
- communication dtype
- bucket size cap

Each bucket owns:

```text
process_group
storage_dtype
comm_dtype
params
ranges
flat_storage
flat_comm, if comm dtype differs from storage dtype
```

Every parameter's gradient buffer is bound to a view into `flat_storage`.
External replacement of those views is treated as an error because it breaks the
optimizer contract.

`zero_grad(set_to_none=False)` is the normal training path. It zeros the flat
bucket buffers and keeps all views bound. `zero_grad(set_to_none=True)` detaches
the views and marks them for rebind before the next forward, but doing that
after a training step has started is forbidden.

## Precision Policy

The wrapper has two precision knobs:

```text
accumulate_grads_in_fp32
reduce_grads_in_fp32
```

If `accumulate_grads_in_fp32=True`, bucket storage is FP32 and the parameter's
logical grad buffer is `param._main_grad_fp32`. The normal `param.grad` is
ephemeral: a post-accumulate hook adds it into the FP32 bucket view and clears
`.grad`.

If `reduce_grads_in_fp32=True`, bucket communication uses FP32. When storage
and communication dtypes differ, the wrapper copies `flat_storage` into
`flat_comm`, reduces `flat_comm`, then copies the result back.

`accumulate_grads_in_fp32=True` requires `reduce_grads_in_fp32=True` in the
current implementation.

## Gradient Reduction Lifecycle

The wrapper registers post-accumulate hooks on parameters. Hooks do not launch
all-reduce directly in arbitrary autograd order. Instead they mark parameters as
ready and increment bucket-ready counters. `_maybe_kick_start_all_reduce()`
launches bucket all-reduces in bucket order once every parameter in the next
bucket is ready.

`no_sync()` sets `require_backward_grad_sync=False`, so hooks accumulate local
gradients without marking buckets ready. PP and gradient accumulation use this
for all non-final microbatch backwards.

`finalize_grad_reduce()` completes the step:

1. verify bucket views are still bound
2. mark parameters whose final synced backward did not run as ready, without
   zeroing their bucket views
3. launch any remaining bucket all-reduces in order
4. wait for all async handles
5. copy communication buffers back to storage if needed
6. reset readiness state
7. sync FP8 logical weight-store grads from anchor parameters

The missing-grad handling matters for MoE because imbalanced routing can leave
some expert parameters unused on a microbatch. If a parameter only received a
gradient during an earlier `no_sync()` accumulation micro-batch, its bucket view
already contains the correct local contribution and must be preserved through
finalization.

## Expert Gradient Scaling

`MultiGroupDistributedDataParallel` averages each bucket over that bucket's
own process group:

```text
dense params:  divide by dense DP x CP size when CP is enabled, otherwise dense DP size
expert params: divide by EP-DP size
```

With CP enabled, "dense DP size" for dense-parameter synchronization means the
dense DP x CP process group size. CP contributes partial sequence gradients for
the same dense parameter replica and must participate in the dense all-reduce.

At the DDP buffer level, expert gradients are scaled by `1 / ep_dp_size`, not
by the dense DP x CP size.

This is intentional because the EP forward path dispatches routed tokens across
the EP-MP dimension before local expert compute. A local expert shard's raw
autograd gradient has already seen contributions from the EP-MP ranks for that
expert-parallel group. After DDP averages over EP-DP, `MoEFusedV2Optimizer`
copies the reduced model gradient into `main_grad` and divides EP params by
`ep_mp_size`.

End-to-end optimizer-consumed expert gradients are therefore:

```text
(1 / ep_dp_size) * (1 / ep_mp_size)
  = 1 / (ep_dp_size * ep_mp_size)
  = 1 / folded_dense_dp_cp_size
```

This is equivalent to Megatron's expert-gradient pre-scale
`edp_size / dp_size`, with CP folded into the dense-DP pool. The factor is
applied in OLMo at optimizer grad intake rather than inside the DDP reducer. If
you inspect `param._main_grad_fp32` immediately after DDP finalization, expert
grads still reflect only the EP-DP average. If you inspect optimizer
`main_grad` or grad norms after `_copy_model_grads_to_main_grads()`, they
reflect the full folded dense-DP x CP scaling.

## FP8 Weight-Store Integration

FP8 expert weights can have logical gradient storage outside normal
`param.grad`. The wrapper calls module-level hooks when they exist:

```text
zero_fp8_weight_store_grads()
sync_fp8_weight_store_grads_from_anchor()
set_fp8_weight_store_main_grads_to_none()
```

The older MXFP8 hook names are still supported as fallbacks.

The flow is:

```text
normal autograd writes anchor parameter grads
MultiGroupDDP reduces anchor grads through bucket views
finalize_grad_reduce() asks the module to copy/sync reduced anchor grads into FP8 weight stores
MoE optimizer consumes the FP8 weight-store grads
```

This keeps the DDP wrapper responsible for distributed reduction while letting
the MoE modules own the logical FP8 weight-store representation.

## Train Module And Optimizer Contract

`MoEV2TransformerTrainModule` calls `model.finalize_grad_reduce()` after the
local forward/backward work is complete:

- once after non-PP microbatch accumulation
- once after the PP schedule returns for each local model part

Then optimizer step reads the reduced gradients.

The training module deliberately zeros model grads with:

```python
model.zero_grad(set_to_none=False)
```

This is important. It keeps bucket views stable and lets the wrapper zero flat
bucket storage directly.

`MoEFusedV2Optimizer` detects `MultiGroupDistributedDataParallel` and expects
the FP32 accumulation-buffer contract. In that mode, model parameters should
have reduced grads in `_main_grad_fp32` and should not depend on persistent
`.grad` tensors.

Current limitation: `reduce_scatter_grads=True` is incompatible with
`MultiGroupDistributedDataParallel` in the train module. The wrapper is the
DDP all-reduce path. If we want reduce-scatter gradients with this backend, that
needs a separate design rather than enabling the old optimizer path blindly.

## PP Interaction

Pipeline parallelism needs manual gradient-sync timing. `CustomPipelineStage`
checks whether the stage submodule is wrapped in `MultiGroupDistributedDataParallel`.
For non-last backwards of a local virtual stage it uses `no_sync()`. On the last
backward it lets hooks mark buckets ready. After the full PP schedule, the train
module calls `finalize_grad_reduce()`.

This is one reason the wrapper exists as an OLMo-controlled class: PP, EP, FP8,
and optimizer state all need to agree on when gradients are local, when they are
globally reduced, and where the reduced tensor lives.

## Things To Be Careful About

- The wrapper assumes a single-device module.
- Buffers are not supported with `param_process_group_fn`.
- The wrapper does not require `torch._dynamo.config.optimize_ddp =
  "python_reducer"`. An old constructor assert and matching `apply_dp()` config
  write were removed because PyTorch's reducer is not used here. The wrapper
  builds its own buckets, registers its own post-accumulate hooks, and launches
  its own all-reduces in `finalize_grad_reduce()` / bucket-ready order.
- Bucket-view integrity is part of correctness; replacing `param.grad` or
  `_main_grad_fp32` externally can corrupt training and is rejected.
- `set_to_none=True` is only safe before a new forward rebinds views.
- EP-sharded parameter tagging must happen before `apply_dp()`.
- EP_MP is not a gradient-reduction group for expert params; EP_DP is.
