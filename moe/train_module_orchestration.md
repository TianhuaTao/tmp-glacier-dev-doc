# MoE V2 Train Module Orchestration

Date: 2026-05-12

## Status

Current reference. This note documents what
`MoEV2TransformerTrainModule` owns and, just as importantly, what it delegates
to the model, DDP wrapper, optimizer, checkpointing, and pipeline runtime.

Main code:

```text
OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py
```

Related notes:

- `dev_notes/moe/v2_architecture_overview.md`
- `dev_notes/moe/ddp_model_topology_and_slots_design.md`
- `dev_notes/moe/context_parallel.md`
- `dev_notes/ddp/multigroup_ddp_backend.md`
- `dev_notes/optimizer/moe_fused_v2_optimizer_state_layout.md`
- `dev_notes/checkpointing/moe_fp8_save_memory_and_topology_portability.md`
- `dev_notes/pipeline_parallel/interleaved_1f1b/runtime_notes.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`

## Short Answer

`MoEV2TransformerTrainModule` is the MoE V2 training orchestrator. It does not
own the MoE forward algorithm, gradient reducer internals, optimizer state
layout, or checkpoint tensor layout. It owns the order in which those systems
are assembled and called.

The high-level lifecycle is:

```text
validate training config
  -> build dense and MoE meshes
  -> split model for PP, if enabled
  -> apply CP to local model parts, if enabled
  -> apply EP to routed experts, if enabled
  -> initialize weights and prewarm EP no-sync symmetric buffers
  -> wrap model parts with MultiGroupDistributedDataParallel
  -> refresh rowwise FP8 caches
  -> build MoEFusedV2Optimizer
  -> attach to Trainer and build PP schedule, if enabled
  -> train/eval/checkpoint
```

## Configuration Boundary

The train module currently assumes:

- Model type is `MoEFusedV2Transformer`.
- Distributed training is required.
- Data parallel config is required and must be DDP-style.
- Tensor parallel is rejected.
- Context parallel is supported for the current Ulysses CP envelope: synced EP
  and rowwise EP no-sync, with or without PP. CP + TBO, CP eval, and CP +
  legacy non-rowwise EP no-sync fail closed.
- Pipeline parallel is supported through the custom pipeline schedule path.
- Generic `Float8Config` is rejected here; MoE rowwise FP8 is a model/EP path
  feature, not the old transformer-wide float8 path.
- Autocast precision is rejected; MoE V2 controls precision through model,
  DDP, optimizer, and rowwise FP8 contracts.

This boundary matters because `MoEV2TransformerTrainModule` is not a generic
Transformer train module with MoE bolted on. It is coupled to MoE V2's EP/DDP
and optimizer contracts.

This assumption fits OLMoE and Qwen 3.5/3.6 MoE because both use
`MoEFusedV2TransformerBlock`: each architectural layer has a sequence-mixer
slot followed by a MoE feed-forward slot. It does not naturally fit
Nemotron-like hybrid stacks, where Mamba, attention, and MoE are separate
one-operation residual blocks.

The active design direction is to keep this train module's setup lifecycle and
MultiGroupDDP/optimizer contracts, but have models expose a DDP topology
manifest:

```text
train blocks:
  PP/checkpoint/scheduling units such as blocks.17

MoE units:
  router + routed experts + shared experts + dispatch capabilities

parameter families:
  dense params vs expert params and their reduction domains
```

Under that design, `MoEFusedV2Transformer` remains the current fully supported
model family. Nemotron-like models can become DDP-stack participants by
exposing MoE units from their standalone MoE blocks, without requiring every
block to become a `MoEFusedV2TransformerBlock`.

Read next:

- `dev_notes/moe/ddp_model_topology_and_slots_design.md`

## Meshes And Groups

The train module builds two meshes:

```text
dense mesh:
  (pp?, dp, cp?)

moe mesh:
  (pp?, ep_dp, ep_mp)
```

The dense mesh is for data-loader DP, CP attention/input sharding, non-expert
parameters, and pipeline placement. The MoE mesh is for expert ownership.

When CP is enabled, the MoE mesh folds the dense `dp x cp` pool into
`ep_dp x ep_mp` so EP workers are shared across CP ranks:

```text
folded_dp_cp = dense_dp * cp
ep_dp        = folded_dp_cp / ep
ep_mp        = ep
```

Expert axes:

```text
EP_MP:
  expert model parallel axis; ranks own different expert shards

EP_DP:
  expert data parallel axis; ranks replicate the same EP_MP shard and reduce
  expert grads together
```

The train module also stores process groups derived from those meshes:

```text
pp_group
dp_group
cp_group
dense_dp_cp_group
ep_dp_group
ep_mp_group
ep_mp_high_priority_group
```

`dp_group` excludes CP and is used for data loading. `dense_dp_cp_group`
includes both DP and CP and is used for dense parameter reduction and PP scalar
metric reduction.

The high-priority EP-MP NCCL group is created when CUDA/NCCL is available. It is
passed into `apply_ep()` so expert-parallel communication can use a separate
priority path where the model supports it.

## Model Assembly Order

`parallelize_and_init_model()` is the assembly point.

Order:

```text
optional PP split
  -> model_part.apply_pp(...)
  -> model_part.apply_cp(...), if CP is enabled
  -> model_part.apply_ep(...), if EP is enabled
  -> activation checkpointing, if configured
  -> init_model_weights(...)
  -> apply_dp(...)
  -> refresh_rowwise_fp8_cache()
```

Important details:

- PP splitting happens before EP and DP wrapping.
- CP is applied after PP splitting and before EP/DDP wrapping.
- `apply_ep()` marks/shards expert modules and installs EP process-group
  knowledge into the model.
- With CP + PP, the train module pre-shards token inputs and propagates
  `cp_already_sharded` / `cp_original_seq_len` through the custom schedule.
- `init_model_weights()` also prewarms EP no-sync symmetric buffers.
- `apply_dp()` wraps each local model part with
  `MultiGroupDistributedDataParallel`.
- In eval-only mode, the train module still casts to forward/backward precision
  and refreshes rowwise FP8 caches, but it skips DDP wrapping and optimizer
  construction.

The model owns forward-path selection. The train module only calls the model or
pipeline schedule after the model has been put into the right parallel shape.

## Symmetric Buffer Prewarm

The train module prewarms EP no-sync symmetric buffers in two places:

```text
init_model_weights()
  normal startup prewarm

on_attach()
  PP lifetime-lease sizing prewarm when PP schedule is known
```

For PP + rowwise no-sync, the module can estimate how many forward activations
per local stage may be alive before the matching backward consumes them. It uses
the pipeline schedule to compute per-stage high-water marks and passes those as
rowwise lifetime lease slots.

If the user sets:

```text
OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS
OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS
```

then the automatic PP estimate is bypassed.

When PP is enabled, EP no-sync requires OLMo-owned symmetric memory. The train
module rejects the legacy PyTorch symmetric-memory backend in this case because
the allocation/rendezvous sequence can hang when PP stages allocate unevenly.

## Training Step

`train_batch()` has two branches.

Without PP:

```text
set model_parts train()
prepare labels and loss denominator
split batch into local microbatches
for each microbatch:
  enter _train_microbatch_context()
  forward model_parts[0]
  backward loss
finalize_grad_reduce() on each model part
post_batch()
record losses and auxiliary metrics
```

With PP:

```text
set model_parts train()
prepare labels and loss denominator
run PipelineSchedule.step(...)
collect final-stage LMOutputWithLoss objects
finalize_grad_reduce() on each model part
post_batch()
reduce/broadcast scalar loss metrics through PP order
record losses and auxiliary metrics
```

Gradient reduction timing is a train-module responsibility:

- Non-PP microbatch accumulation uses `no_sync()` for non-last microbatches
  when configured.
- PP schedules suppress sync internally for non-final local backwards.
- After the local backward work is complete, the train module calls
  `finalize_grad_reduce()` on every local model part.

`finalize_grad_reduce()` belongs to the DDP/model wrapper. The train module
decides when it is safe to call.

## Optimizer Step And Grad Clearing

The optimizer is built after model parallelization:

```text
MoEFusedV2OptimizerConfig.build(self.model_parts, self, strict=False)
```

`optim_step()` owns:

```text
optional scheduler LR update
  -> optim.step()
  -> refresh_rowwise_fp8_cache()
  -> record grad norm / skipped-step metrics
  -> model.post_optim_step()
```

Refreshing rowwise FP8 caches after optimizer step is required because optimizer
main params are the source of truth for updated weights, while rowwise FP8
expert compute may consume cached q/scale forms.

`zero_grads()` deliberately does:

```python
model.zero_grad(set_to_none=False)
```

This keeps DDP bucket views and FP32 accumulation buffers stable. The optimizer
consumes gradients; it does not own model grad-buffer clearing.

Current limitation:

```text
reduce_scatter_grads=True
```

is incompatible with `MultiGroupDistributedDataParallel` in this module.

## Eval Path

`eval_batch()` is forward-only and runs under `torch.no_grad()`.

Current constraints:

- CP eval is rejected.
- TP eval is rejected.

Without PP, eval calls the single model part directly.

With PP, eval:

```text
pads batch dim to a multiple of PP size
  -> PipelineSchedule.step(..., forward_only=True)
  -> removes padding
  -> merges final-stage outputs
```

Only the final PP stage returns `LMOutputWithLoss`; non-final stages return
`None`. The train module merges the final-stage microbatch outputs back into a
single local eval result.

## Checkpoint Path

The generic train-module state-dict methods are disabled:

```text
state_dict()
state_dict_to_load()
load_state_dict()
```

MoE V2 uses direct checkpoint methods instead:

```text
save_state_dict_direct()
load_state_dict_direct()
```

Save:

```text
optim.state_dict()
  -> torch.distributed.checkpoint.save(...)
  -> optim.load_state_dict(state_dict, reset_optimizer_moments_on_load=False)
  -> torch.cuda.empty_cache()
```

Load for training:

```text
optim.state_dict()
  -> DCP load into that structure
  -> optim.load_state_dict(...)
  -> optim._copy_main_params_to_model_params()
  -> torch.cuda.empty_cache()
```

Load for eval-only builds a model-weight state dict from checkpoint `.main`
entries and can represent EP-sharded parameters as DTensors over
`("ep_dp", "ep_mp")`.

Checkpoint tensor layout and topology portability are optimizer/checkpointing
concerns. The train module owns the save/load call path and the eval-only
adapter.

## Ownership Boundaries

Use this split when debugging:

| System | Owns |
| --- | --- |
| Train module | Setup order, meshes, process groups, PP schedule attachment, prewarm calls, train/eval loops, optimizer/checkpoint call order. |
| Model/block | Forward-path selection, EP application, PP application, FP8 cache refresh implementation, auxiliary metrics. Future topology work should expose these through train-block and MoE-unit specs instead of relying only on concrete block classes. |
| `MultiGroupDistributedDataParallel` | Dense DP x CP and EP-DP gradient reduction, buckets, no-sync, FP8 weight-store grad sync. |
| `MoEFusedV2Optimizer` | FP32 main params, AdamW/Muon states, grad intake, clipping/skip-step behavior, checkpoint state tensors. |
| Trainer/checkpointer | Global loop, checkpoint directory layout, trainer state, calling the train-module direct checkpoint hooks. |

## Common Gotchas

- Rowwise FP8 is not enabled through the train module's `Float8Config`.
- `state_dict()` being unimplemented is intentional for MoE V2.
- Eval-only still needs precision casting and FP8 cache refresh.
- PP changes when prewarm can be fully sized; some rowwise lifetime sizing needs
  the pipeline schedule, so it happens in `on_attach()`.
- CP is a sequence-parallel axis, not data-loader DP. If CP ranks receive
  different instances, the topology is wrong.
- Loss logging under PP only comes from final-stage outputs, then the train
  module propagates scalar metrics across the PP group.
